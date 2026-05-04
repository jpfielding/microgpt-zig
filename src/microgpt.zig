// microgpt.zig — the most atomic way to train and run inference for a GPT
// in pure, dependency-free Zig. A port of Karpathy's microgpt.py.
// This file is the complete algorithm. Everything else is just efficiency.
//
// Zig 0.15.2. The substrate is a `Value` carrying a tagged-union `Op`. The
// union IS the graph: each variant names its operator and holds a pointer
// to each operand. backward() switches on the union to push local gradients
// to children — no stored local_grads, no index arena.
const std = @import("std");
const Allocator = std.mem.Allocator;

// RNG — PCG-XSL-RR 128/64, seed (42, 42), + Box-Muller. Order among chaos.
// Preserved bit-for-bit with the Rust sibling port.
const Rng = struct {
    state: u128,
    inc: u128,
    norm_cache: ?f64 = null,

    fn init(seed_state: u64, seed_inc: u64) Rng {
        var r: Rng = .{ .state = 0, .inc = (@as(u128, seed_inc) << 1) | 1 };
        _ = r.nextU64();
        r.state +%= @as(u128, seed_state);
        _ = r.nextU64();
        return r;
    }

    fn nextU64(r: *Rng) u64 {
        const old = r.state;
        r.state = old *% 0x2360ED051FC65DA44385DF649FCCF645 +% r.inc;
        const xor: u64 = @as(u64, @truncate(old >> 64)) ^ @as(u64, @truncate(old));
        return std.math.rotr(u64, xor, @as(u32, @as(u6, @truncate(old >> 122))));
    }

    fn uniform(r: *Rng) f64 {
        return @as(f64, @floatFromInt(r.nextU64() >> 11)) * (1.0 / @as(f64, @floatFromInt(@as(u64, 1) << 53)));
    }

    fn norm(r: *Rng) f64 {
        if (r.norm_cache) |c| {
            r.norm_cache = null;
            return c;
        }
        // Clamp tiny u1 (matches the Rust sibling port) so log is finite without
        // consuming extra PCG draws that would desync the two streams.
        var ua: f64 = r.uniform();
        if (ua < 1e-300) ua = 1e-300;
        const ub = r.uniform();
        const mag = @sqrt(-2.0 * @log(ua));
        const two_pi = 2.0 * std.math.pi;
        r.norm_cache = mag * @sin(two_pi * ub);
        return mag * @cos(two_pi * ub);
    }

    fn shuffle(r: *Rng, comptime T: type, slice: []T) void {
        var i: usize = slice.len;
        while (i > 1) {
            i -= 1;
            const j: usize = @intCast(r.nextU64() % (@as(u64, i) + 1));
            std.mem.swap(T, &slice[i], &slice[j]);
        }
    }
};

// Autograd — a Value is a node; its Op is how it was produced.
const Op = union(enum) {
    leaf,
    add: [2]*Value,
    mul: [2]*Value,
    pow: struct { a: *Value, p: f64 },
    log: *Value,
    exp_: *Value, // avoid shadowing @exp
    relu: *Value,
};
const Value = struct { data: f64, grad: f64 = 0, op: Op };

/// All ops share one shape: allocate a Value, set data+op, return pointer.
/// The arena owns every temporary; parameters are allocated elsewhere.
fn mkVal(a: Allocator, data: f64, op: Op) !*Value {
    const v = try a.create(Value);
    v.* = .{ .data = data, .op = op };
    return v;
}
fn leafV(a: Allocator, x: f64) !*Value { return mkVal(a, x, .leaf); }
fn addV(a: Allocator, x: *Value, y: *Value) !*Value { return mkVal(a, x.data + y.data, .{ .add = .{ x, y } }); }
fn mulV(a: Allocator, x: *Value, y: *Value) !*Value { return mkVal(a, x.data * y.data, .{ .mul = .{ x, y } }); }
fn powV(a: Allocator, x: *Value, p: f64) !*Value { return mkVal(a, std.math.pow(f64, x.data, p), .{ .pow = .{ .a = x, .p = p } }); }
fn logV(a: Allocator, x: *Value) !*Value { return mkVal(a, @log(x.data), .{ .log = x }); }
fn expV(a: Allocator, x: *Value) !*Value { return mkVal(a, @exp(x.data), .{ .exp_ = x }); }
fn reluV(a: Allocator, x: *Value) !*Value { return mkVal(a, if (x.data > 0) x.data else 0, .{ .relu = x }); }
fn negV(a: Allocator, x: *Value) !*Value { return mulV(a, x, try leafV(a, -1.0)); }
fn subV(a: Allocator, x: *Value, y: *Value) !*Value { return addV(a, x, try negV(a, y)); }
fn divV(a: Allocator, x: *Value, y: *Value) !*Value { return mulV(a, x, try powV(a, y, -1.0)); }

/// Iterative two-phase DFS topo + reverse accumulation. macOS stacks are
/// tight; recursion is not safe here.
const Frame = struct { v: *Value, cursor: u8 };

fn backward(root: *Value, scratch: Allocator, topo: *std.ArrayList(*Value), visited: *std.AutoHashMap(*Value, void), stack: *std.ArrayList(Frame)) !void {
    topo.clearRetainingCapacity();
    stack.clearRetainingCapacity();
    visited.clearRetainingCapacity();

    try visited.put(root, {});
    try stack.append(scratch, .{ .v = root, .cursor = 0 });
    while (stack.items.len > 0) {
        const top = &stack.items[stack.items.len - 1];
        const child: ?*Value = switch (top.v.op) {
            .leaf => null,
            .add, .mul => |c| if (top.cursor < 2) c[top.cursor] else null,
            .pow => |c| if (top.cursor < 1) c.a else null,
            .log, .exp_, .relu => |c| if (top.cursor < 1) c else null,
        };
        if (child) |c| {
            top.cursor += 1;
            if (!(try visited.getOrPut(c)).found_existing)
                try stack.append(scratch, .{ .v = c, .cursor = 0 });
        } else {
            try topo.append(scratch, top.v);
            _ = stack.pop();
        }
    }

    root.grad = 1.0;
    var i: usize = topo.items.len;
    while (i > 0) {
        i -= 1;
        const n = topo.items[i];
        switch (n.op) {
            .leaf => {},
            .add => |c| { c[0].grad += n.grad; c[1].grad += n.grad; },
            .mul => |c| { c[0].grad += c[1].data * n.grad; c[1].grad += c[0].data * n.grad; },
            .pow => |c| { c.a.grad += c.p * std.math.pow(f64, c.a.data, c.p - 1.0) * n.grad; },
            .log => |c| c.grad += (1.0 / c.data) * n.grad,
            .exp_ => |c| c.grad += n.data * n.grad, // d(e^x)/dx = e^x = n.data
            .relu => |c| if (c.data > 0) { c.grad += n.grad; },
        }
    }
}

// Let there be a Dataset `docs`: list[str] of documents (e.g. a list of names)
fn loadDocs(alloc: Allocator, path: []const u8, rng: *Rng) !std.ArrayList([]u8) {
    if (std.fs.cwd().access(path, .{})) {} else |_| {
        std.debug.print("input.txt missing — downloading via curl...\n", .{});
        const url = "https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt";
        const res = std.process.Child.run(.{ .allocator = alloc, .argv = &.{ "curl", "-fsSL", url, "-o", path }, .max_output_bytes = 1 << 20 }) catch |e| {
            std.debug.print("could not run curl: {s}. install curl or fetch manually.\n", .{@errorName(e)});
            return e;
        };
        defer alloc.free(res.stdout);
        defer alloc.free(res.stderr);
        if (res.term != .Exited or res.term.Exited != 0) {
            std.debug.print("curl failed (term={any}):\n{s}\n", .{ res.term, res.stderr });
            return error.CurlFailed;
        }
    }
    const file = try std.fs.cwd().openFile(path, .{});
    defer file.close();
    const contents = try file.readToEndAlloc(alloc, 64 * 1024 * 1024);
    defer alloc.free(contents);

    var docs: std.ArrayList([]u8) = .empty;
    var it = std.mem.splitScalar(u8, contents, '\n');
    while (it.next()) |raw| {
        const t = std.mem.trim(u8, raw, " \t\r\n");
        if (t.len > 0) try docs.append(alloc, try alloc.dupe(u8, t));
    }
    rng.shuffle([]u8, docs.items);
    return docs;
}

// Tokenizer — unique codepoints in the dataset become token ids 0..n-1; BOS is id len(uchars).
const Vocab = struct {
    uchars: []u32,
    char_id: std.AutoHashMap(u32, u32),
    bos: u32,
    vocab_size: u32,
    alloc: Allocator,
    fn deinit(v: *Vocab) void { v.alloc.free(v.uchars); v.char_id.deinit(); }
};

/// Yield each codepoint of `s` to `sink(ctx, cp)`. Malformed bytes skip by 1.
fn walkCp(s: []const u8, ctx: anytype, comptime sink: fn (@TypeOf(ctx), u32) anyerror!void) !void {
    var i: usize = 0;
    while (i < s.len) {
        const n = std.unicode.utf8ByteSequenceLength(s[i]) catch { i += 1; continue; };
        if (i + n > s.len) break;
        if (std.unicode.utf8Decode(s[i .. i + n])) |cp| try sink(ctx, @as(u32, cp)) else |_| {}
        i += n;
    }
}

fn buildVocab(alloc: Allocator, docs: []const []const u8) !Vocab {
    var seen = std.AutoHashMap(u32, void).init(alloc);
    defer seen.deinit();
    for (docs) |d| try walkCp(d, &seen, struct {
        fn f(s: *std.AutoHashMap(u32, void), cp: u32) anyerror!void { try s.put(cp, {}); }
    }.f);

    var uchars = try alloc.alloc(u32, seen.count());
    var it = seen.keyIterator();
    var i: usize = 0;
    while (it.next()) |k| : (i += 1) uchars[i] = k.*;
    std.mem.sort(u32, uchars, {}, std.sort.asc(u32));

    var char_id = std.AutoHashMap(u32, u32).init(alloc);
    errdefer char_id.deinit();
    try char_id.ensureTotalCapacity(@intCast(uchars.len));
    for (uchars, 0..) |c, idx| char_id.putAssumeCapacity(c, @intCast(idx));
    return .{ .uchars = uchars, .char_id = char_id, .bos = @intCast(uchars.len), .vocab_size = @intCast(uchars.len + 1), .alloc = alloc };
}

const TokCtx = struct { list: *std.ArrayList(u32), alloc: Allocator, vocab: *const Vocab };
fn tokenize(list: *std.ArrayList(u32), alloc: Allocator, s: []const u8, vocab: *const Vocab) !void {
    var ctx = TokCtx{ .list = list, .alloc = alloc, .vocab = vocab };
    try walkCp(s, &ctx, struct {
        fn f(c: *TokCtx, cp: u32) anyerror!void {
            if (c.vocab.char_id.get(cp)) |id| try c.list.append(c.alloc, id);
        }
    }.f);
}

// Initialize the parameters, to store the knowledge of the model.
// Follow GPT-2, blessed among the GPTs, with minor differences: layernorm -> rmsnorm, no biases, GeLU -> ReLU.
const n_layer: usize = 1;
const n_embd: usize = 16;
const block_size: usize = 16;
const n_head: usize = 4;
const head_dim: usize = n_embd / n_head;
const init_std: f64 = 0.08;

/// A matrix is `[][]*Value`: nout rows, nin columns. Pointers live in GPA-owned
/// memory (parameter lifetime == program lifetime).
const Matrix = [][]*Value;

fn newMatrix(alloc: Allocator, nout: usize, nin: usize, rng: *Rng) !Matrix {
    const rows = try alloc.alloc([]*Value, nout);
    for (rows) |*rp| {
        const row = try alloc.alloc(*Value, nin);
        for (row) |*slot| {
            const v = try alloc.create(Value);
            v.* = .{ .data = rng.norm() * init_std, .op = .leaf };
            slot.* = v;
        }
        rp.* = row;
    }
    return rows;
}

fn freeMatrix(alloc: Allocator, m: Matrix) void {
    for (m) |row| {
        for (row) |p| alloc.destroy(p);
        alloc.free(row);
    }
    alloc.free(m);
}

const Layer = struct {
    attn_wq: Matrix, attn_wk: Matrix, attn_wv: Matrix, attn_wo: Matrix,
    mlp_fc1: Matrix, mlp_fc2: Matrix,
};

/// Initialize the parameters, to store the knowledge of the model.
/// Field order below (and in Layer above) defines the params[] flattening,
/// which Adam's per-parameter momentum slots depend on.
const State = struct {
    wte: Matrix,
    wpe: Matrix,
    lm_head: Matrix,
    layers: [n_layer]Layer,

    fn init(alloc: Allocator, vocab_size: u32, rng: *Rng) !State {
        var s: State = undefined;
        s.wte     = try newMatrix(alloc, vocab_size, n_embd, rng);
        s.wpe     = try newMatrix(alloc, block_size, n_embd, rng);
        s.lm_head = try newMatrix(alloc, vocab_size, n_embd, rng);
        for (&s.layers) |*l| {
            l.attn_wq = try newMatrix(alloc, n_embd,     n_embd, rng);
            l.attn_wk = try newMatrix(alloc, n_embd,     n_embd, rng);
            l.attn_wv = try newMatrix(alloc, n_embd,     n_embd, rng);
            l.attn_wo = try newMatrix(alloc, n_embd,     n_embd, rng);
            l.mlp_fc1 = try newMatrix(alloc, 4 * n_embd, n_embd, rng);
            l.mlp_fc2 = try newMatrix(alloc, n_embd,     4 * n_embd, rng);
        }
        return s;
    }

    fn deinit(self: *State, alloc: Allocator) void {
        for ([_]Matrix{ self.wte, self.wpe, self.lm_head }) |m| freeMatrix(alloc, m);
        for (self.layers) |l| {
            for ([_]Matrix{ l.attn_wq, l.attn_wk, l.attn_wv, l.attn_wo, l.mlp_fc1, l.mlp_fc2 }) |m| freeMatrix(alloc, m);
        }
    }

    /// Flatten params in canonical order (wte, wpe, lm_head, then per-layer six
    /// matrices in Layer field order), each row-major. Order is load-bearing
    /// for Adam to match the Rust sibling port bit-for-bit.
    fn flattenParams(self: *const State, alloc: Allocator) ![]*Value {
        var total: usize = 0;
        const gm = [_]Matrix{ self.wte, self.wpe, self.lm_head };
        for (gm) |m| for (m) |row| { total += row.len; };
        for (self.layers) |l| {
            for ([_]Matrix{ l.attn_wq, l.attn_wk, l.attn_wv, l.attn_wo, l.mlp_fc1, l.mlp_fc2 }) |m|
                for (m) |row| { total += row.len; };
        }
        const out = try alloc.alloc(*Value, total);
        var i: usize = 0;
        const push = struct { fn f(o: []*Value, k: *usize, m: Matrix) void {
            for (m) |row| for (row) |p| { o[k.*] = p; k.* += 1; };
        }}.f;
        for (gm) |m| push(out, &i, m);
        for (self.layers) |l| {
            for ([_]Matrix{ l.attn_wq, l.attn_wk, l.attn_wv, l.attn_wo, l.mlp_fc1, l.mlp_fc2 }) |m| push(out, &i, m);
        }
        return out;
    }
};

// linear / softmax / rmsnorm — module-level free functions, like Python.

fn linear(a: Allocator, x: []const *Value, w: Matrix) ![]*Value {
    const out = try a.alloc(*Value, w.len);
    for (w, 0..) |row, i| {
        std.debug.assert(row.len == x.len);
        var s = try leafV(a, 0);
        for (row, x) |wi, xi| s = try addV(a, s, try mulV(a, wi, xi));
        out[i] = s;
    }
    return out;
}

fn softmax(a: Allocator, logits: []const *Value) ![]*Value {
    var mx = logits[0].data;
    for (logits[1..]) |l| if (l.data > mx) { mx = l.data; };
    const mxL = try leafV(a, mx);
    const exps = try a.alloc(*Value, logits.len);
    for (logits, 0..) |l, i| exps[i] = try expV(a, try subV(a, l, mxL));
    var total = try leafV(a, 0);
    for (exps) |e| total = try addV(a, total, e);
    const out = try a.alloc(*Value, logits.len);
    for (exps, 0..) |e, i| out[i] = try divV(a, e, total);
    return out;
}

fn rmsnorm(a: Allocator, x: []const *Value) ![]*Value {
    var sq = try leafV(a, 0);
    for (x) |xi| sq = try addV(a, sq, try mulV(a, xi, xi));
    const ms = try mulV(a, sq, try leafV(a, 1.0 / @as(f64, @floatFromInt(x.len))));
    const scale = try powV(a, try addV(a, ms, try leafV(a, 1e-5)), -0.5);
    const out = try a.alloc(*Value, x.len);
    for (x, 0..) |xi, i| out[i] = try mulV(a, xi, scale);
    return out;
}

// gpt — free function mapping (token, position, KV) through the residual
// tower to logits. KV cache per layer is an ArrayList of full K/V vectors,
// one entry per processed position; entries are arena-lived []*Value.

const KV = [n_layer]std.ArrayList([]*Value);

fn kvInit() KV {
    var kv: KV = undefined;
    for (0..n_layer) |li| kv[li] = .empty;
    return kv;
}

fn gpt(a: Allocator, state: *const State, token_id: u32, pos_id: u32, keys: *KV, values: *KV) ![]*Value {
    const tok_emb = state.wte[token_id];
    const pos_emb = state.wpe[pos_id];
    // joint token and position embedding
    var x = try a.alloc(*Value, n_embd);
    for (0..n_embd) |i| x[i] = try addV(a, tok_emb[i], pos_emb[i]);
    // note: not redundant due to backward pass via the residual connection
    x = try rmsnorm(a, x);

    for (state.layers, 0..) |layer, li| {
        // 1) Multi-head Attention block
        const x_res = x;
        const xn = try rmsnorm(a, x);
        const q = try linear(a, xn, layer.attn_wq);
        const k = try linear(a, xn, layer.attn_wk);
        const v = try linear(a, xn, layer.attn_wv);
        try keys[li].append(a, k);
        try values[li].append(a, v);
        const x_attn = try a.alloc(*Value, n_embd);
        const scaleL = try leafV(a, 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim))));
        for (0..n_head) |h| {
            const hs = h * head_dim;
            const q_h = q[hs .. hs + head_dim];
            const T = keys[li].items.len;
            const logits = try a.alloc(*Value, T);
            for (0..T) |t| {
                const k_h = keys[li].items[t][hs .. hs + head_dim];
                var s = try leafV(a, 0);
                for (0..head_dim) |j| s = try addV(a, s, try mulV(a, q_h[j], k_h[j]));
                logits[t] = try mulV(a, s, scaleL);
            }
            const aw = try softmax(a, logits);
            for (0..head_dim) |j| {
                var s = try leafV(a, 0);
                for (0..T) |t| {
                    const v_h = values[li].items[t][hs .. hs + head_dim];
                    s = try addV(a, s, try mulV(a, aw[t], v_h[j]));
                }
                x_attn[hs + j] = s;
            }
        }
        const x_proj = try linear(a, x_attn, layer.attn_wo);
        x = try a.alloc(*Value, n_embd);
        for (0..n_embd) |i| x[i] = try addV(a, x_proj[i], x_res[i]);
        // 2) MLP block
        const x_res2 = x;
        const xn2 = try rmsnorm(a, x);
        const h1 = try linear(a, xn2, layer.mlp_fc1);
        for (h1) |*hi| hi.* = try reluV(a, hi.*);
        const h2 = try linear(a, h1, layer.mlp_fc2);
        x = try a.alloc(*Value, n_embd);
        for (0..n_embd) |i| x[i] = try addV(a, h2[i], x_res2[i]);
    }
    return linear(a, x, state.lm_head);
}

fn weightedPick(rng: *Rng, weights: []const f64) usize {
    var total: f64 = 0;
    for (weights) |w| total += w;
    const x = rng.uniform() * total;
    var c: f64 = 0;
    for (weights, 0..) |w, i| {
        c += w;
        if (x < c) return i;
    }
    return weights.len - 1;
}

// main — repeat in sequence, then let the model babble back to us.
pub fn main() !void {
    var gpa: std.heap.GeneralPurposeAllocator(.{}) = .{};
    defer { if (gpa.deinit() == .leak) std.debug.print("LEAK DETECTED\n", .{}); }
    const alloc = gpa.allocator();

    var stdout_buf: [4096]u8 = undefined;
    var stdout_file = std.fs.File.stdout();
    var stdout_writer = stdout_file.writer(&stdout_buf);
    const w = &stdout_writer.interface;

    var rng = Rng.init(42, 42);

    var docs = try loadDocs(alloc, "input.txt", &rng);
    defer { for (docs.items) |d| alloc.free(d); docs.deinit(alloc); }
    try w.print("num docs: {d}\n", .{docs.items.len});

    var vocab = try buildVocab(alloc, docs.items);
    defer vocab.deinit();
    try w.print("vocab size: {d}\n", .{vocab.vocab_size});

    var state = try State.init(alloc, vocab.vocab_size, &rng);
    defer state.deinit(alloc);
    const params = try state.flattenParams(alloc);
    defer alloc.free(params);
    try w.print("num params: {d}\n", .{params.len});

    // Let there be Adam, the blessed optimizer and its buffers.
    const num_steps: usize = 1000;
    const learning_rate: f64 = 0.01;
    const beta1: f64 = 0.85;
    const beta2: f64 = 0.99;
    const eps_adam: f64 = 1e-8;
    const m_buf = try alloc.alloc(f64, params.len);
    const v_buf = try alloc.alloc(f64, params.len);
    defer alloc.free(m_buf);
    defer alloc.free(v_buf);
    @memset(m_buf, 0);
    @memset(v_buf, 0);

    // Per-step arena for graph temporaries. Reset at the top of every step
    // and every inference sample — never shared across steps.
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();

    // Scratch buffers for backward, reused across steps.
    var topo: std.ArrayList(*Value) = .empty;
    var stack: std.ArrayList(Frame) = .empty;
    var visited = std.AutoHashMap(*Value, void).init(alloc);
    defer topo.deinit(alloc);
    defer stack.deinit(alloc);
    defer visited.deinit();

    try w.flush();

    // Repeat in sequence.
    var step: usize = 0;
    while (step < num_steps) : (step += 1) {
        _ = arena.reset(.retain_capacity);
        const a = arena.allocator();

        const doc = docs.items[step % docs.items.len];
        var tokens: std.ArrayList(u32) = .empty;
        try tokens.append(a, vocab.bos);
        try tokenize(&tokens, a, doc, &vocab);
        try tokens.append(a, vocab.bos);

        const n: usize = @min(block_size, tokens.items.len - 1);

        var keys = kvInit();
        var values = kvInit();

        // Forward the token sequence through the model, building up the
        // computation graph all the way to the loss.
        var sum_loss = try leafV(a, 0);
        for (0..n) |pos_id| {
            const token_id = tokens.items[pos_id];
            const target_id = tokens.items[pos_id + 1];
            const logits = try gpt(a, &state, token_id, @intCast(pos_id), &keys, &values);
            const probs = try softmax(a, logits);
            sum_loss = try addV(a, sum_loss, try negV(a, try logV(a, probs[target_id])));
        }
        // final average loss over the document sequence. May yours be low.
        const loss = try mulV(a, sum_loss, try leafV(a, 1.0 / @as(f64, @floatFromInt(n))));

        // Backward the loss, calculating the gradients w.r.t. all model params.
        try backward(loss, alloc, &topo, &visited, &stack);

        // Adam update with linear learning rate decay.
        const lr_t = learning_rate * (1.0 - @as(f64, @floatFromInt(step)) / @as(f64, @floatFromInt(num_steps)));
        const b1p = std.math.pow(f64, beta1, @as(f64, @floatFromInt(step + 1)));
        const b2p = std.math.pow(f64, beta2, @as(f64, @floatFromInt(step + 1)));
        for (params, 0..) |p, i| {
            m_buf[i] = beta1 * m_buf[i] + (1 - beta1) * p.grad;
            v_buf[i] = beta2 * v_buf[i] + (1 - beta2) * p.grad * p.grad;
            p.data -= lr_t * (m_buf[i] / (1 - b1p)) / (@sqrt(v_buf[i] / (1 - b2p)) + eps_adam);
            p.grad = 0;
        }

        try w.print("\rstep {d:4} / {d:4} | loss {d:.4}", .{ step + 1, num_steps, loss.data });
        try w.flush();
    }

    try w.print("\n--- inference (new, hallucinated names) ---\n", .{});
    try w.flush();

    // Inference: may the model babble back to us.
    const temperature: f64 = 0.5;
    var sample: usize = 0;
    while (sample < 20) : (sample += 1) {
        _ = arena.reset(.retain_capacity);
        const a = arena.allocator();

        var keys = kvInit();
        var values = kvInit();

        var token_id: u32 = vocab.bos;
        var out_buf: [block_size * 4]u8 = undefined;
        var out_len: usize = 0;
        const inv_temp = try leafV(a, 1.0 / temperature);

        for (0..block_size) |pos_id| {
            const logits = try gpt(a, &state, token_id, @intCast(pos_id), &keys, &values);
            const scaled = try a.alloc(*Value, logits.len);
            for (logits, 0..) |l, i| scaled[i] = try mulV(a, l, inv_temp);
            const probs = try softmax(a, scaled);

            const weights = try a.alloc(f64, probs.len);
            for (probs, 0..) |pi, i| weights[i] = pi.data;

            token_id = @intCast(weightedPick(&rng, weights));
            if (token_id == vocab.bos) break;
            out_len += try std.unicode.utf8Encode(@intCast(vocab.uchars[token_id]), out_buf[out_len..]);
        }

        try w.print("sample {d:2}: {s}\n", .{ sample + 1, out_buf[0..out_len] });
        try w.flush();
    }
}
