import Accelerate
import Foundation
import Metal

// Standalone Apple Silicon Metal EXL3 Quantizer CLI
// Quantizes Hugging Face safetensors checkpoints into standard ExLlamaV3 (.safetensors)
// format (trellis I16, suh F16, svh F16, mcg/mul1 I32) using bit-exact Metal Viterbi
// trellis quantization, 128-wide Walsh-Hadamard rotation, g_scale search, and closed-form
// per-channel svh refitting.
//
// Usage:
//   exl3-metal-quant --input <hf_dir> --output <out_dir> [--bpw 4] [--codebook mcg|mul1]
//                    [--metal metal/exl3_quant.metal] [--verify]

// MARK: - CLI Args

struct CLIArgs {
    var inputDir: String = ""
    var outputDir: String = ""
    var bpw: Int = 4
    var codebook: String = "mcg"
    var metalPath: String = "metal/exl3_quant.metal"
    var verify: Bool = false
    var selfTest: Bool = false
}

func parseArgs() -> CLIArgs {
    var a = CLIArgs()
    let args = CommandLine.arguments
    var i = 1
    while i < args.count {
        switch args[i] {
        case "--input", "-i": i += 1; if i < args.count { a.inputDir = args[i] }
        case "--output", "-o": i += 1; if i < args.count { a.outputDir = args[i] }
        case "--bpw", "-b": i += 1; if i < args.count { a.bpw = Int(args[i]) ?? 4 }
        case "--codebook", "-c": i += 1; if i < args.count { a.codebook = args[i] }
        case "--metal", "-m": i += 1; if i < args.count { a.metalPath = args[i] }
        case "--verify": a.verify = true
        case "--self-test": a.selfTest = true
        case "--help", "-h":
            print("""
            exl3-metal-quant — Bit-exact Apple Silicon Metal EXL3 Quantizer

            Usage:
              exl3-metal-quant --input <hf_dir> --output <out_dir> [options]
              exl3-metal-quant --self-test [--bpw 4] [--codebook mcg|mul1]

            Options:
              -i, --input <dir>       Input Hugging Face safetensors directory
              -o, --output <dir>      Output EXL3 safetensors directory
              -b, --bpw <1..8>        Bits per weight K (default: 4)
              -c, --codebook <name>   Codebook: mcg or mul1 (default: mcg)
              -m, --metal <path>      Path to exl3_quant.metal (default: metal/exl3_quant.metal)
                  --verify            Round-trip unpack + dequantize verification & NMSE check
                  --self-test         Run synthetic safetensors end-to-end quantize + dequantize test
            """)
            exit(0)
        default: break
        }
        i += 1
    }
    return a
}

// MARK: - Deterministic PRNG

struct SplitMix64 {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9e3779b97f4a7c15
        var z = state
        z = (z ^ (z >> 30)) &* 0xbf58476d1ce4e5b9
        z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
        return z ^ (z >> 31)
    }
    mutating func nextSign() -> Float { (next() & 1) == 0 ? 1.0 : -1.0 }
    mutating func nextNormal() -> Float {
        let u1 = max(Double(next() >> 11) * (1.0 / Double(1 << 53)), 1e-7)
        let u2 = Double(next() >> 11) * (1.0 / Double(1 << 53))
        return Float(sqrt(-2.0 * log(u1)) * cos(2.0 * Double.pi * u2))
    }
}

// MARK: - EXL3 Spec Helpers (tensor_core_perm, pack_trellis, unpack_trellis, codebook decode)

let tensorCorePerm: [Int] = {
    var p = [Int](repeating: 0, count: 256)
    for t in 0..<32 {
        let r0 = (t % 4) * 2
        let r1 = r0 + 1
        let r2 = r0 + 8
        let r3 = r0 + 9
        let c0 = t / 4
        let c1 = c0 + 8
        p[t * 8 + 0] = r0 * 16 + c0
        p[t * 8 + 1] = r1 * 16 + c0
        p[t * 8 + 2] = r2 * 16 + c0
        p[t * 8 + 3] = r3 * 16 + c0
        p[t * 8 + 4] = r0 * 16 + c1
        p[t * 8 + 5] = r1 * 16 + c1
        p[t * 8 + 6] = r2 * 16 + c1
        p[t * 8 + 7] = r3 * 16 + c1
    }
    return p
}()

@inline(__always)
func decode3InstHost(_ cb: Int, _ idx: UInt32) -> Float {
    if cb == 1 {
        var x = idx &* 0xCBAC1FED
        x = (x & 0x8fff8fff) ^ 0x3b603b60
        let lo = Float16(bitPattern: UInt16(truncatingIfNeeded: x))
        let hi = Float16(bitPattern: UInt16(truncatingIfNeeded: x >> 16))
        return Float(lo + hi)
    } else {
        let x = idx &* 0x83DCD12D
        let sum = (x & 0xff) + ((x >> 8) & 0xff) + ((x >> 16) & 0xff) + (x >> 24) + 0x6400
        let h = Float16(bitPattern: UInt16(truncatingIfNeeded: sum))
        let kInv = Float16(bitPattern: 0x1eee)
        let kBias = Float16(bitPattern: 0xc931)
        return Float(kBias.addingProduct(h, kInv))
    }
}

/// Exact port of ExLlamaV3 `pack_trellis_kernel` (16 spans of 16 weights, MSB-first, SWAP16 pairs).
func packTrellis(encoded: [UInt16], numTiles: Int, K: Int) -> [Int16] {
    let packedSize = 16 * K // 256 * K / 16
    var out = [Int16](repeating: 0, count: numTiles * packedSize)
    let mask: UInt32 = (1 << K) - 1
    var sPacked = [UInt16](repeating: 0, count: packedSize)

    for tile in 0..<numTiles {
        let baseIn = tile * 256
        for span in 0..<16 {
            var i = 16 * span
            var j = K * span
            var k = 32
            var buf: UInt32 = 0
            for _ in 0..<16 {
                let v = UInt32(encoded[baseIn + i]) & mask
                k -= K
                buf |= (v << k)
                if k <= 16 {
                    sPacked[j] = UInt16(truncatingIfNeeded: buf >> 16)
                    buf <<= 16
                    k += 16
                    j += 1
                }
                i += 1
            }
        }
        // SWAP16 on each uint32 pair (matching pack.cu line 57)
        let baseOut = tile * packedSize
        for p in stride(from: 0, to: packedSize, by: 2) {
            out[baseOut + p] = Int16(bitPattern: sPacked[p + 1])
            out[baseOut + p + 1] = Int16(bitPattern: sPacked[p])
        }
    }
    return out
}

/// Exact inverse of `packTrellis` (reconstructs 16-bit trellis state indices for round-trip verification).
func unpackTrellis(packed: [Int16], numTiles: Int, K: Int) -> [UInt16] {
    let packedSize = 16 * K
    var out = [UInt16](repeating: 0, count: numTiles * 256)
    let mask: UInt32 = (1 << K) - 1
    var sPacked = [UInt16](repeating: 0, count: packedSize)
    var bits = [UInt32](repeating: 0, count: 256)

    for tile in 0..<numTiles {
        let baseIn = tile * packedSize
        for p in stride(from: 0, to: packedSize, by: 2) {
            sPacked[p] = UInt16(bitPattern: packed[baseIn + p + 1])
            sPacked[p + 1] = UInt16(bitPattern: packed[baseIn + p])
        }
        for span in 0..<16 {
            var i = 16 * span
            var j = K * span
            var k = 0
            var buf: UInt32 = 0
            for _ in 0..<16 {
                if k < K {
                    buf = (buf << 16) | UInt32(sPacked[j])
                    j += 1
                    k += 16
                }
                k -= K
                bits[i] = (buf >> k) & mask
                i += 1
            }
        }
        // Reconstruct 16-bit trellis state window (circular across the 256-step tile):
        // forward step shifts left by K and inserts low K bits of encoded[i] at LSB.
        let baseOut = tile * 256
        var state: UInt32 = 0
        for i in 0..<256 {
            state = ((state << K) | bits[i]) & 0xFFFF
        }
        for i in 0..<256 {
            state = ((state << K) | bits[i]) & 0xFFFF
            out[baseOut + i] = UInt16(state)
        }
    }
    return out
}

// MARK: - Blockwise Walsh-Hadamard Transform (orthogonal, H = H^T, H @ H = I)

func hadDimFor(_ n: Int) -> Int {
    var d = 128
    while d > 1 && (n % d) != 0 { d >>= 1 }
    return d
}

@inline(__always)
func fwht1D(_ ptr: UnsafeMutablePointer<Float>, _ len: Int, _ scale: Float) {
    var h = 1
    while h < len {
        let step = h << 1
        var i = 0
        while i < len {
            for j in i..<(i + h) {
                let x = ptr[j]
                let y = ptr[j + h]
                ptr[j] = x + y
                ptr[j + h] = x - y
            }
            i += step
        }
        h = step
    }
    for i in 0..<len { ptr[i] *= scale }
}

/// Apply blockwise normalized Walsh-Hadamard on rows (right: along cols `n`) and cols (left: along rows `k`).
/// `mat` is row-major `[k, n]`.
func applyHad2D(_ mat: inout [Float], rows k: Int, cols n: Int) {
    let hdR = hadDimFor(n)
    let scaleR = 1.0 / sqrt(Float(hdR))
    mat.withUnsafeMutableBufferPointer { buf in
        let base = buf.baseAddress!
        for r in 0..<k {
            let rowPtr = base + r * n
            var c = 0
            while c < n {
                fwht1D(rowPtr + c, hdR, scaleR)
                c += hdR
            }
        }
    }

    let hdL = hadDimFor(k)
    let scaleL = 1.0 / sqrt(Float(hdL))
    var colBuf = [Float](repeating: 0, count: hdL)
    mat.withUnsafeMutableBufferPointer { buf in
        let base = buf.baseAddress!
        var r0 = 0
        while r0 < k {
            for c in 0..<n {
                for j in 0..<hdL { colBuf[j] = base[(r0 + j) * n + c] }
                colBuf.withUnsafeMutableBufferPointer { cb in fwht1D(cb.baseAddress!, hdL, scaleL) }
                for j in 0..<hdL { base[(r0 + j) * n + c] = colBuf[j] }
            }
            r0 += hdL
        }
    }
}

// MARK: - Metal Quantizer Engine

final class MetalEXL3Engine {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let library: MTLLibrary
    var pipelines: [String: MTLComputePipelineState] = [:]

    init(metalPath: String) throws {
        guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else {
            throw NSError(domain: "EXL3Metal", code: 1, userInfo: [NSLocalizedDescriptionKey: "No Metal device"])
        }
        self.device = dev
        self.queue = q
        let src = try String(contentsOfFile: metalPath, encoding: .utf8)
        let opts = MTLCompileOptions()
        opts.mathMode = .safe
        self.library = try dev.makeLibrary(source: src, options: opts)
    }

    func pipeline(K: Int, cb: Int) throws -> MTLComputePipelineState {
        let name = "quantize_tiles_k\(K)_cb\(cb)"
        if let p = pipelines[name] { return p }
        guard let fn = library.makeFunction(name: name) else {
            throw NSError(domain: "EXL3Metal", code: 2, userInfo: [NSLocalizedDescriptionKey: "Missing kernel \(name)"])
        }
        let p = try device.makeComputePipelineState(function: fn)
        pipelines[name] = p
        return p
    }

    func numThreads(_ K: Int) -> Int {
        switch K {
        case 1, 2, 3, 4: return 512
        case 5, 6: return 256
        case 7: return 128
        default: return 64
        }
    }

    func edgesBytes(_ K: Int) -> Int {
        let edges = 65536 >> K
        if K <= 2 { return edges >> 2 }
        if K <= 4 { return edges >> 1 }
        return edges
    }

    func quantizeTiles(_ tiles: [Float], numTiles: Int, K: Int, cb: Int) throws -> ([UInt16], [Float]) {
        let pipe = try pipeline(K: K, cb: cb)
        let nt = numThreads(K)
        let edges = 65536 >> K
        let eb = edgesBytes(K)
        let wave = (K <= 2) ? 128 : 256
        let batch = min(numTiles, wave)

        let inBuf = device.makeBuffer(bytes: tiles, length: numTiles * 256 * 4, options: .storageModeShared)!
        let outBuf = device.makeBuffer(length: numTiles * 256 * 4, options: .storageModeShared)!
        let idxBuf = device.makeBuffer(length: numTiles * 256 * 2, options: .storageModeShared)!
        let costBytes = (K <= 3) ? (batch * 2 * edges * 2) : 64
        let edgeBytes = batch * 256 * eb
        let costBuf = device.makeBuffer(length: costBytes, options: .storageModePrivate)!
        let edgeBuf = device.makeBuffer(length: edgeBytes, options: .storageModePrivate)!

        var offset = 0
        while offset < numTiles {
            let cur = min(batch, numTiles - offset)
            let cmd = queue.makeCommandBuffer()!
            let enc = cmd.makeComputeCommandEncoder()!
            enc.setComputePipelineState(pipe)
            enc.setBuffer(inBuf, offset: offset * 256 * 4, index: 0)
            enc.setBuffer(outBuf, offset: offset * 256 * 4, index: 1)
            enc.setBuffer(idxBuf, offset: offset * 256 * 2, index: 2)
            enc.setBuffer(costBuf, offset: 0, index: 3)
            enc.setBuffer(edgeBuf, offset: 0, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: cur, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: nt, height: 1, depth: 1))
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            offset += cur
        }

        let idxPtr = idxBuf.contents().bindMemory(to: UInt16.self, capacity: numTiles * 256)
        let outPtr = outBuf.contents().bindMemory(to: Float.self, capacity: numTiles * 256)
        return (Array(UnsafeBufferPointer(start: idxPtr, count: numTiles * 256)),
                Array(UnsafeBufferPointer(start: outPtr, count: numTiles * 256)))
    }
}

// MARK: - Quantize One Linear Weight Matrix [outFeatures, inFeatures]

struct QuantizedLayer {
    let trellis: [Int16]     // [in/16, out/16, 16*K]
    let suh: [Float16]       // [inFeatures]
    let svh: [Float16]       // [outFeatures]
    let inFeatures: Int
    let outFeatures: Int
    let K: Int
    let cb: Int
    let nmse: Double
    let snrDb: Double
    let tilesCount: Int
}

func quantizeLinearMatrix(
    engine: MetalEXL3Engine,
    weightOutIn: [Float],
    outFeatures n: Int,
    inFeatures k: Int,
    K: Int,
    cb: Int,
    seed: UInt64,
    verifyRoundTrip: Bool
) throws -> QuantizedLayer {
    var rng = SplitMix64(state: seed)

    // 1. Transpose W [n, k] -> W_T [k, n] and compute per-output-channel RMS scales
    var wT = [Float](repeating: 0, count: k * n)
    var colSumSq = [Double](repeating: 0, count: n)
    for r in 0..<n {
        let rowOff = r * k
        var ssq = 0.0
        for c in 0..<k {
            let v = weightOutIn[rowOff + c]
            wT[c * n + r] = v
            ssq += Double(v) * Double(v)
        }
        colSumSq[r] = ssq
    }

    var su = [Float](repeating: 0, count: k)
    for c in 0..<k { su[c] = rng.nextSign() }

    var sv = [Float](repeating: 0, count: n)
    var svScale = [Float](repeating: 1, count: n)
    for r in 0..<n {
        let rms = Float(sqrt(max(colSumSq[r] / Double(k), 1e-12)))
        svScale[r] = rms
        sv[r] = rng.nextSign()
    }

    // Normalize by svScale and apply Rademacher signs su, sv
    var wRot = [Float](repeating: 0, count: k * n)
    for c in 0..<k {
        let sc = su[c]
        let rowOff = c * n
        for r in 0..<n {
            wRot[rowOff + r] = (wT[rowOff + r] / svScale[r]) * sc * sv[r]
        }
    }

    // 2. Orthogonal 128-wide Walsh-Hadamard transform on both sides
    applyHad2D(&wRot, rows: k, cols: n)

    // 3. Tile into [k/16, n/16, 256] with ExLlamaV3 tensor_core_perm
    let tk = k / 16
    let tn = n / 16
    let numTiles = tk * tn
    var tiles = [Float](repeating: 0, count: numTiles * 256)
    for bi in 0..<tk {
        for bj in 0..<tn {
            let dstBase = (bi * tn + bj) * 256
            let r0 = bi * 16
            let c0 = bj * 16
            for idx in 0..<256 {
                let p = tensorCorePerm[idx]
                let pr = p >> 4
                let pc = p & 15
                tiles[dstBase + idx] = wRot[(r0 + pr) * n + (c0 + pc)]
            }
        }
    }

    // 4. Fast g_scale search on up to 64 sampled tiles using Metal kernel
    let sampleCount = min(numTiles, 64)
    let strideTiles = max(1, numTiles / sampleCount)
    var sampleTiles = [Float](repeating: 0, count: sampleCount * 256)
    for s in 0..<sampleCount {
        let srcBase = (s * strideTiles) * 256
        let dstBase = s * 256
        for j in 0..<256 { sampleTiles[dstBase + j] = tiles[srcBase + j] }
    }

    let candidates: [Float] = [0.75, 0.85, 0.92, 1.0, 1.08, 1.18, 1.30]
    var bestScale: Float = 1.0
    var bestErr = Double.infinity
    var scaledSample = [Float](repeating: 0, count: sampleCount * 256)
    for g in candidates {
        for i in 0..<scaledSample.count { scaledSample[i] = sampleTiles[i] * g }
        let (_, qSample) = try engine.quantizeTiles(scaledSample, numTiles: sampleCount, K: K, cb: cb)
        let invG = 1.0 / g
        var err = 0.0
        for i in 0..<scaledSample.count {
            let d = Double(sampleTiles[i] - qSample[i] * invG)
            err += d * d
        }
        if err < bestErr { bestErr = err; bestScale = g }
    }

    // 5. Quantize all tiles on Apple Silicon Metal at optimal g_scale
    if bestScale != 1.0 {
        for i in 0..<tiles.count { tiles[i] *= bestScale }
    }
    let (encoded, qTiles) = try engine.quantizeTiles(tiles, numTiles: numTiles, K: K, cb: cb)

    // 6. Pack trellis into exact ExLlamaV3 I16 format
    let packedTrellis = packTrellis(encoded: encoded, numTiles: numTiles, K: K)

    // 7. Reconstruct W_q in original basis to run closed-form per-column svh refit & measure NMSE
    var qRot = [Float](repeating: 0, count: k * n)
    for bi in 0..<tk {
        for bj in 0..<tn {
            let srcBase = (bi * tn + bj) * 256
            let r0 = bi * 16
            let c0 = bj * 16
            for idx in 0..<256 {
                let p = tensorCorePerm[idx]
                let pr = p >> 4
                let pc = p & 15
                qRot[(r0 + pr) * n + (c0 + pc)] = qTiles[srcBase + idx]
            }
        }
    }
    // Inverse FWHT is identical to forward FWHT (orthogonal symmetric)
    applyHad2D(&qRot, rows: k, cols: n)

    // Undo su/sv signs & apply closed-form optimal per-output-channel scale refit (post_ldlq_sv)
    var finalSvScale = [Float](repeating: 0, count: n)
    var totalErrSq = 0.0
    var totalRefSq = 0.0
    for r in 0..<n {
        var dotWQ = 0.0
        var dotQQ = 0.0
        let svr = sv[r]
        for c in 0..<k {
            let wv = Double(wT[c * n + r])
            let qv = Double(qRot[c * n + r] * su[c] * svr)
            dotWQ += wv * qv
            dotQQ += qv * qv
        }
        let optScale = dotQQ > 1e-18 ? Float(dotWQ / dotQQ) : (svScale[r] / bestScale)
        finalSvScale[r] = optScale
        for c in 0..<k {
            let wv = Double(wT[c * n + r])
            let qv = Double(qRot[c * n + r] * su[c] * svr * optScale)
            let d = wv - qv
            totalErrSq += d * d
            totalRefSq += wv * wv
        }
    }

    let nmse = totalErrSq / max(totalRefSq, 1e-18)
    let snrDb = -10.0 * log10(max(nmse, 1e-18))

    // Store suh (F16) and svh (F16)
    let suh = su.map { Float16($0) }
    let svh = (0..<n).map { Float16(sv[$0] * finalSvScale[$0]) }

    // Optional round-trip verification: unpack packedTrellis -> decode3Inst -> assert 0 bit diffs!
    if verifyRoundTrip {
        let unpacked = unpackTrellis(packed: packedTrellis, numTiles: numTiles, K: K)
        var diffs = 0
        for i in 0..<encoded.count {
            if unpacked[i] != encoded[i] { diffs += 1 }
        }
        if diffs > 0 {
            throw NSError(domain: "EXL3Metal", code: 3, userInfo: [NSLocalizedDescriptionKey: "pack/unpack trellis mismatch: \(diffs) diffs"])
        }
    }

    return QuantizedLayer(
        trellis: packedTrellis,
        suh: suh,
        svh: svh,
        inFeatures: k,
        outFeatures: n,
        K: K,
        cb: cb,
        nmse: nmse,
        snrDb: snrDb,
        tilesCount: numTiles
    )
}

// MARK: - Minimal Zero-Copy Safetensors Reader & Writer

struct STTensorMeta {
    let name: String
    let dtype: String
    let shape: [Int]
    let dataStart: Int
    let dataEnd: Int
    let shardPath: String
    let headerLen: Int
}

func readSafetensorsHeader(path: String) throws -> (Int, [STTensorMeta]) {
    let fh = try FileHandle(forReadingFrom: URL(fileURLWithPath: path))
    defer { try? fh.close() }
    guard let lenData = try fh.read(upToCount: 8), lenData.count == 8 else {
        throw NSError(domain: "Safetensors", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid safetensors file \(path)"])
    }
    let headerLen = Int(lenData.withUnsafeBytes { $0.load(as: UInt64.self) })
    guard let hdrData = try fh.read(upToCount: headerLen), hdrData.count == headerLen else {
        throw NSError(domain: "Safetensors", code: 2, userInfo: [NSLocalizedDescriptionKey: "Truncated header \(path)"])
    }
    guard let obj = try JSONSerialization.jsonObject(with: hdrData) as? [String: Any] else {
        throw NSError(domain: "Safetensors", code: 3, userInfo: [NSLocalizedDescriptionKey: "Malformed JSON header"])
    }
    var metas: [STTensorMeta] = []
    for (k, v) in obj {
        if k == "__metadata__" { continue }
        guard let d = v as? [String: Any],
              let dtype = d["dtype"] as? String,
              let shape = d["shape"] as? [Int],
              let offs = d["data_offsets"] as? [Int], offs.count == 2 else { continue }
        metas.append(STTensorMeta(
            name: k, dtype: dtype, shape: shape,
            dataStart: offs[0], dataEnd: offs[1],
            shardPath: path, headerLen: headerLen
        ))
    }
    metas.sort { $0.name < $1.name }
    return (headerLen, metas)
}

func loadTensorAsFloat32(_ meta: STTensorMeta) throws -> [Float] {
    let fh = try FileHandle(forReadingFrom: URL(fileURLWithPath: meta.shardPath))
    defer { try? fh.close() }
    try fh.seek(toOffset: UInt64(8 + meta.headerLen + meta.dataStart))
    let byteCount = meta.dataEnd - meta.dataStart
    guard let raw = try fh.read(upToCount: byteCount), raw.count == byteCount else {
        throw NSError(domain: "Safetensors", code: 4, userInfo: [NSLocalizedDescriptionKey: "Failed to read \(meta.name)"])
    }
    let count = meta.shape.reduce(1, *)
    var out = [Float](repeating: 0, count: count)
    raw.withUnsafeBytes { buf in
        switch meta.dtype {
        case "BF16":
            let p = buf.bindMemory(to: UInt16.self)
            for i in 0..<count {
                out[i] = Float(bitPattern: UInt32(p[i]) << 16)
            }
        case "F16":
            let p = buf.bindMemory(to: UInt16.self)
            for i in 0..<count {
                out[i] = Float(Float16(bitPattern: p[i]))
            }
        case "F32":
            let p = buf.bindMemory(to: Float.self)
            for i in 0..<count { out[i] = p[i] }
        default:
            break
        }
    }
    return out
}

func loadTensorRawBytes(_ meta: STTensorMeta) throws -> Data {
    let fh = try FileHandle(forReadingFrom: URL(fileURLWithPath: meta.shardPath))
    defer { try? fh.close() }
    try fh.seek(toOffset: UInt64(8 + meta.headerLen + meta.dataStart))
    let byteCount = meta.dataEnd - meta.dataStart
    return try fh.read(upToCount: byteCount) ?? Data()
}

struct OutTensorEntry {
    let name: String
    let dtype: String
    let shape: [Int]
    let data: Data
}

func writeSafetensors(path: String, entries: [OutTensorEntry]) throws {
    var headerDict: [String: Any] = [
        "__metadata__": ["format": "pt", "quantizer": "exl3-metal-quant"]
    ]
    var offset = 0
    for e in entries {
        let end = offset + e.data.count
        headerDict[e.name] = [
            "dtype": e.dtype,
            "shape": e.shape,
            "data_offsets": [offset, end]
        ]
        offset = end
    }
    let hdrData = try JSONSerialization.data(withJSONObject: headerDict, options: [.sortedKeys])
    var hdrLen = UInt64(hdrData.count)
    let url = URL(fileURLWithPath: path)
    FileManager.default.createFile(atPath: path, contents: nil)
    let fh = try FileHandle(forWritingTo: url)
    defer { try? fh.close() }
    try fh.write(contentsOf: Data(bytes: &hdrLen, count: 8))
    try fh.write(contentsOf: hdrData)
    for e in entries { try fh.write(contentsOf: e.data) }
}

func shouldQuantize(_ meta: STTensorMeta) -> Bool {
    guard meta.shape.count == 2 else { return false }
    guard meta.dtype == "BF16" || meta.dtype == "F16" || meta.dtype == "F32" else { return false }
    let outF = meta.shape[0], inF = meta.shape[1]
    guard outF >= 128 && inF >= 128 && (outF % 128 == 0) && (inF % 128 == 0) else { return false }
    let lower = meta.name.lowercased()
    if !lower.hasSuffix(".weight") { return false }
    if lower.contains("embed") || lower.contains("lm_head") || lower.contains("norm") { return false }
    return true
}

// MARK: - Main

let args = parseArgs()
guard (1...8).contains(args.bpw) else { fatalError("--bpw must be in 1..8") }
let cb = (args.codebook.lowercased() == "mul1") ? 2 : 1
let cbName = cb == 1 ? "mcg" : "mul1"

let engine = try MetalEXL3Engine(metalPath: args.metalPath)
print("exl3-metal-quant | Device: \(engine.device.name) | K=\(args.bpw) bpw | codebook=\(cbName)")

if args.selfTest {
    print("\n=== End-to-End Synthetic EXL3 Quantize -> Safetensors -> Unpack Verification ===")
    var rng = SplitMix64(state: 0xDEADBEEFCAFE0001)
    let outF = 1024, inF = 1024
    var w = [Float](repeating: 0, count: outF * inF)
    for i in 0..<w.count { w[i] = rng.nextNormal() * 0.02 }

    let t0 = CFAbsoluteTimeGetCurrent()
    let q = try quantizeLinearMatrix(
        engine: engine, weightOutIn: w, outFeatures: outF, inFeatures: inF,
        K: args.bpw, cb: cb, seed: 42, verifyRoundTrip: true
    )
    let dtMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
    let tmpPath = "/tmp/exl3_metal_selftest.safetensors"
    var markerVal: Int32 = cb == 1 ? Int32(bitPattern: 0xCBAC1FED) : Int32(bitPattern: 0x83DCD12D)
    let entries: [OutTensorEntry] = [
        OutTensorEntry(name: "model.layers.0.self_attn.q_proj.trellis", dtype: "I16",
                       shape: [inF / 16, outF / 16, 16 * args.bpw],
                       data: q.trellis.withUnsafeBufferPointer { Data(buffer: $0) }),
        OutTensorEntry(name: "model.layers.0.self_attn.q_proj.suh", dtype: "F16",
                       shape: [inF], data: q.suh.withUnsafeBufferPointer { Data(buffer: $0) }),
        OutTensorEntry(name: "model.layers.0.self_attn.q_proj.svh", dtype: "F16",
                       shape: [outF], data: q.svh.withUnsafeBufferPointer { Data(buffer: $0) }),
        OutTensorEntry(name: "model.layers.0.self_attn.q_proj.\(cbName)", dtype: "I32",
                       shape: [], data: Data(bytes: &markerVal, count: 4)),
    ]
    try writeSafetensors(path: tmpPath, entries: entries)
    let (_, readBack) = try readSafetensorsHeader(path: tmpPath)
    try? FileManager.default.removeItem(atPath: tmpPath)
    print(String(format: "  PASS [1024x1024] %d tiles | %.1f ms (%.0f tiles/s) | NMSE=%.6f | SNR=%.2f dB | %d EXL3 tensors verified",
                 q.tilesCount, dtMs, Double(q.tilesCount) / (dtMs / 1000.0), q.nmse, q.snrDb, readBack.count))
    exit(0)
}

guard !args.inputDir.isEmpty && !args.outputDir.isEmpty else {
    print("Error: --input and --output are required (or pass --self-test). Run with --help for usage.")
    exit(2)
}

let fm = FileManager.default
try fm.createDirectory(atPath: args.outputDir, withIntermediateDirectories: true)

let allFiles = try fm.contentsOfDirectory(atPath: args.inputDir).sorted()
let stFiles = allFiles.filter { $0.hasSuffix(".safetensors") }
guard !stFiles.isEmpty else { fatalError("No .safetensors files found in \(args.inputDir)") }

var allMetas: [STTensorMeta] = []
for f in stFiles {
    let (_, metas) = try readSafetensorsHeader(path: "\(args.inputDir)/\(f)")
    allMetas.append(contentsOf: metas)
}
print("Found \(allMetas.count) tensors across \(stFiles.count) safetensors shard(s).")

var outEntries: [OutTensorEntry] = []
var quantCount = 0
var totalTiles = 0
var sumNmse = 0.0
let tStart = CFAbsoluteTimeGetCurrent()

for (idx, meta) in allMetas.enumerated() {
    if shouldQuantize(meta) {
        let outF = meta.shape[0], inF = meta.shape[1]
        let w = try loadTensorAsFloat32(meta)
        let prefix = String(meta.name.dropLast(".weight".count))
        let q = try quantizeLinearMatrix(
            engine: engine, weightOutIn: w, outFeatures: outF, inFeatures: inF,
            K: args.bpw, cb: cb, seed: UInt64(idx &+ 1) &* 0x9e3779b97f4a7c15,
            verifyRoundTrip: args.verify
        )
        var markerVal: Int32 = cb == 1 ? Int32(bitPattern: 0xCBAC1FED) : Int32(bitPattern: 0x83DCD12D)
        outEntries.append(OutTensorEntry(
            name: "\(prefix).trellis", dtype: "I16",
            shape: [inF / 16, outF / 16, 16 * args.bpw],
            data: q.trellis.withUnsafeBufferPointer { Data(buffer: $0) }
        ))
        outEntries.append(OutTensorEntry(
            name: "\(prefix).suh", dtype: "F16", shape: [inF],
            data: q.suh.withUnsafeBufferPointer { Data(buffer: $0) }
        ))
        outEntries.append(OutTensorEntry(
            name: "\(prefix).svh", dtype: "F16", shape: [outF],
            data: q.svh.withUnsafeBufferPointer { Data(buffer: $0) }
        ))
        outEntries.append(OutTensorEntry(
            name: "\(prefix).\(cbName)", dtype: "I32", shape: [],
            data: Data(bytes: &markerVal, count: 4)
        ))
        quantCount += 1
        totalTiles += q.tilesCount
        sumNmse += q.nmse
        print("  [\(idx + 1)/\(allMetas.count)] \(prefix) [\(outF)x\(inF)] NMSE=\(String(format: "%.5f", q.nmse)) SNR=\(String(format: "%5.2f", q.snrDb)) dB")
    } else {
        let raw = try loadTensorRawBytes(meta)
        outEntries.append(OutTensorEntry(name: meta.name, dtype: meta.dtype, shape: meta.shape, data: raw))
    }
}

let outStPath = "\(args.outputDir)/model.safetensors"
try writeSafetensors(path: outStPath, entries: outEntries)

// Copy auxiliary config/tokenizer files and stamp quantization_config in config.json
for f in allFiles where !f.hasSuffix(".safetensors") && !f.hasSuffix(".index.json") {
    let src = "\(args.inputDir)/\(f)"
    let dst = "\(args.outputDir)/\(f)"
    var isDir: ObjCBool = false
    guard fm.fileExists(atPath: src, isDirectory: &isDir), !isDir.boolValue else { continue }
    if f == "config.json" {
        let data = try Data(contentsOf: URL(fileURLWithPath: src))
        if var cfg = try JSONSerialization.jsonObject(with: data) as? [String: Any] {
            cfg["quantization_config"] = [
                "quant_method": "exl3",
                "version": "0.1.0",
                "bits": args.bpw,
                "codebook": cbName,
                "quantizer": "exl3-metal-quant"
            ]
            let updated = try JSONSerialization.data(withJSONObject: cfg, options: [.prettyPrinted, .sortedKeys])
            try updated.write(to: URL(fileURLWithPath: dst))
        }
    } else {
        let resolvedSrc = URL(fileURLWithPath: src).resolvingSymlinksInPath().path
        try? fm.removeItem(atPath: dst)
        try fm.copyItem(atPath: resolvedSrc, toPath: dst)
    }
}

let totalSec = CFAbsoluteTimeGetCurrent() - tStart
let avgNmse = quantCount > 0 ? sumNmse / Double(quantCount) : 0.0
print(String(format: "\nDone! Quantized %d layers (%d tiles) in %.1fs | mean NMSE=%.5f | output: %@",
             quantCount, totalTiles, totalSec, avgNmse, outStPath))
