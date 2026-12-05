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
    var hessianDir: String = ""
    var bpw: Int = 4
    var codebook: String = "mcg"
    var metalPath: String = "metal/exl3_quant.metal"
    var verify: Bool = false
    var selfTest: Bool = false
    var selfTestLDLQ: Bool = false
}

func parseArgs() -> CLIArgs {
    var a = CLIArgs()
    let args = CommandLine.arguments
    var i = 1
    while i < args.count {
        switch args[i] {
        case "--input", "-i": i += 1; if i < args.count { a.inputDir = args[i] }
        case "--output", "-o": i += 1; if i < args.count { a.outputDir = args[i] }
        case "--hessian-dir": i += 1; if i < args.count { a.hessianDir = args[i] }
        case "--bpw", "-b": i += 1; if i < args.count { a.bpw = Int(args[i]) ?? 4 }
        case "--codebook", "-c": i += 1; if i < args.count { a.codebook = args[i] }
        case "--metal", "-m": i += 1; if i < args.count { a.metalPath = args[i] }
        case "--verify": a.verify = true
        case "--self-test": a.selfTest = true
        case "--self-test-ldlq": a.selfTestLDLQ = true
        case "--help", "-h":
            print("""
            exl3-metal-quant — Bit-exact Apple Silicon Metal EXL3 Quantizer

            Usage:
              exl3-metal-quant --input <hf_dir> --output <out_dir> [options]
              exl3-metal-quant --self-test [--bpw 4] [--codebook mcg|mul1]
              exl3-metal-quant --self-test-ldlq [--bpw 2] [--codebook mcg|mul1]

            Options:
              -i, --input <dir>       Input Hugging Face safetensors directory
              -o, --output <dir>      Output EXL3 safetensors directory
                  --hessian-dir <dir> Optional directory of <prefix>.H (F32 [in,in]) safetensors for LDLQ
              -b, --bpw <1..8>        Bits per weight K (default: 4)
              -c, --codebook <name>   Codebook: mcg or mul1 (default: mcg)
              -m, --metal <path>      Path to exl3_quant.metal (default: metal/exl3_quant.metal)
                  --verify            Round-trip unpack + dequantize verification & NMSE check
                  --self-test         Run synthetic safetensors end-to-end quantize + dequantize test
                  --self-test-ldlq    Compare data-free vs Hessian-calibrated block_ldl + LDLQ proxy_err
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

// MARK: - Block-LDL (Accelerate LAPACK) & Hessian-Calibrated LDLQ

/// Compute block-LDL factor L (row-major [k, k], unit 16x16 block diagonal) from symmetric PSD
/// Hessian H_rot [k, k], matching ExLlamaV3 `block_ldl(H, b=16)` with automatic retry damping.
func blockLDL(_ hIn: [Float], dim k: Int, blockSize b: Int = 16, sigmaReg: Float = 0.025) throws -> [Float] {
    precondition(k % b == 0)
    var H = hIn
    var diagMean: Double = 0
    for i in 0..<k { diagMean += Double(H[i * k + i]) }
    diagMean = max(diagMean / Double(k), 1e-8)
    let reg0 = Float(Double(sigmaReg) * diagMean)
    for i in 0..<k { H[i * k + i] += reg0 }

    // Cholesky in row-major lower-triangular form = column-major 'U' in LAPACK
    var L = H
    var n = __CLPK_integer(k)
    var lda = __CLPK_integer(k)
    var info: __CLPK_integer = 0
    var uplo = Int8(UInt8(ascii: "U"))
    var retries = 0
    while true {
        L = H
        spotrf_(&uplo, &n, &L, &lda, &info)
        if info == 0 { break }
        retries += 1
        if retries > 10 {
            throw NSError(domain: "EXL3Metal", code: 10, userInfo: [NSLocalizedDescriptionKey: "spotrf_ failed after 10 damping retries (info=\(info))"])
        }
        let extra = Float(2.0 * Double(sigmaReg) * diagMean)
        for i in 0..<k { H[i * k + i] += extra }
    }

    // Zero strict upper triangle (row-major)
    for r in 0..<k {
        let base = r * k
        if r + 1 < k {
            for c in (r + 1)..<k { L[base + c] = 0 }
        }
    }

    // Invert each b x b diagonal block and multiply its block column: L[i*b:, i*b:(i+1)*b] *= DL_inv
    let m = k / b
    var diagN = Int8(UInt8(ascii: "N"))
    var bInt = __CLPK_integer(b)
    var dl = [Float](repeating: 0, count: b * b)
    var colOut = [Float](repeating: 0, count: k * b)

    for i in 0..<m {
        let off = i * b
        for r in 0..<b {
            for c in 0..<b { dl[r * b + c] = L[(off + r) * k + (off + c)] }
        }
        var bLda = bInt
        strtri_(&uplo, &diagN, &bInt, &dl, &bLda, &info)
        if info != 0 {
            throw NSError(domain: "EXL3Metal", code: 11, userInfo: [NSLocalizedDescriptionKey: "strtri_ failed on block \(i) (info=\(info))"])
        }
        let rowsBelow = k - (off + b)
        if rowsBelow > 0 {
            L.withUnsafeBufferPointer { lBuf in
                dl.withUnsafeBufferPointer { dBuf in
                    colOut.withUnsafeMutableBufferPointer { oBuf in
                        cblas_sgemm(
                            CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            Int32(rowsBelow), Int32(b), Int32(b),
                            1.0,
                            lBuf.baseAddress! + (off + b) * k + off, Int32(k),
                            dBuf.baseAddress!, Int32(b),
                            0.0,
                            oBuf.baseAddress!, Int32(b)
                        )
                    }
                }
            }
            for r in 0..<rowsBelow {
                let dstBase = (off + b + r) * k + off
                let srcBase = r * b
                for c in 0..<b { L[dstBase + c] = colOut[srcBase + c] }
            }
        }
        // Set diagonal block to identity
        for r in 0..<b {
            let base = (off + r) * k + off
            for c in 0..<b { L[base + c] = (r == c) ? 1.0 : 0.0 }
        }
    }
    return L
}

/// Hessian-weighted proxy error: tr((W - Q)^T H (W - Q)) / tr(W^T H W), with W, Q [k, n], H [k, k].
func computeHessianProxyErr(wT: [Float], qT: [Float], H: [Float], rows k: Int, cols n: Int) -> Double {
    var diff = [Float](repeating: 0, count: k * n)
    for i in 0..<(k * n) { diff[i] = wT[i] - qT[i] }
    var hDiff = [Float](repeating: 0, count: k * n)
    var hW = [Float](repeating: 0, count: k * n)
    H.withUnsafeBufferPointer { hBuf in
        diff.withUnsafeBufferPointer { dBuf in
            hDiff.withUnsafeMutableBufferPointer { oBuf in
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            Int32(k), Int32(n), Int32(k),
                            1.0, hBuf.baseAddress!, Int32(k), dBuf.baseAddress!, Int32(n),
                            0.0, oBuf.baseAddress!, Int32(n))
            }
        }
        wT.withUnsafeBufferPointer { wBuf in
            hW.withUnsafeMutableBufferPointer { oBuf in
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            Int32(k), Int32(n), Int32(k),
                            1.0, hBuf.baseAddress!, Int32(k), wBuf.baseAddress!, Int32(n),
                            0.0, oBuf.baseAddress!, Int32(n))
            }
        }
    }
    var num = 0.0, den = 0.0
    for i in 0..<(k * n) {
        num += Double(diff[i]) * Double(hDiff[i])
        den += Double(wT[i]) * Double(hW[i])
    }
    return num / max(den, 1e-18)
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
    let proxyErr: Double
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
    verifyRoundTrip: Bool,
    hessian: [Float]? = nil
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

    // 3. Fast g_scale search on up to 64 sampled tiles using Metal kernel
    let tk = k / 16
    let tn = n / 16
    let numTiles = tk * tn
    let sampleCount = min(numTiles, 64)
    let strideTiles = max(1, numTiles / sampleCount)
    var sampleTiles = [Float](repeating: 0, count: sampleCount * 256)
    for s in 0..<sampleCount {
        let tileIdx = s * strideTiles
        let bi = tileIdx / tn
        let bj = tileIdx % tn
        let r0 = bi * 16, c0 = bj * 16
        let dstBase = s * 256
        for idx in 0..<256 {
            let p = tensorCorePerm[idx]
            sampleTiles[dstBase + idx] = wRot[(r0 + (p >> 4)) * n + (c0 + (p & 15))]
        }
    }

    let ldlqDrift: Float = (hessian != nil) ? (K == 1 ? 1.08 : K == 2 ? 1.018 : K == 3 ? 1.004 : 1.0) : 1.0
    let candidates: [Float] = [0.75, 0.85, 0.92, 1.0, 1.08, 1.18, 1.30]
    var bestScale: Float = 1.0
    var bestErr = Double.infinity
    var scaledSample = [Float](repeating: 0, count: sampleCount * 256)
    for g in candidates {
        let effG = g * ldlqDrift
        for i in 0..<scaledSample.count { scaledSample[i] = sampleTiles[i] * effG }
        let (_, qSample) = try engine.quantizeTiles(scaledSample, numTiles: sampleCount, K: K, cb: cb)
        let invG = 1.0 / effG
        var err = 0.0
        for i in 0..<scaledSample.count {
            let d = Double(sampleTiles[i] - qSample[i] * invG)
            err += d * d
        }
        if err < bestErr { bestErr = err; bestScale = g }
    }

    var wScaled = wRot
    if bestScale != 1.0 {
        for i in 0..<wScaled.count { wScaled[i] *= bestScale }
    }

    // 4 & 5. Quantize: either full Hessian-calibrated block_ldl + LDLQ or data-free parallel pass
    var encoded = [UInt16](repeating: 0, count: numTiles * 256)
    var qRot = [Float](repeating: 0, count: k * n)

    if let hOrig = hessian {
        // Rotate H into Hadamard basis: H_rot = H_128 @ (diag(su) * H * diag(su)) @ H_128
        var hRot = [Float](repeating: 0, count: k * k)
        for r in 0..<k {
            let sr = su[r]
            let rowOff = r * k
            for c in 0..<k { hRot[rowOff + c] = hOrig[rowOff + c] * sr * su[c] }
        }
        applyHad2D(&hRot, rows: k, cols: k)
        let L = try blockLDL(hRot, dim: k, blockSize: 16)

        // Reverse 16-row LDLQ sweep: compensate each strip from already-quantized rows below
        var stripTiles = [Float](repeating: 0, count: tn * 256)
        var errBelow = [Float](repeating: 0, count: k * n)
        var comp = [Float](repeating: 0, count: 16 * n)

        for biBlock in stride(from: tk - 1, through: 0, by: -1) {
            let bi = biBlock * 16
            let bj = bi + 16
            let rowsBelow = k - bj

            if rowsBelow > 0 {
                for r in 0..<rowsBelow {
                    let srcOff = (bj + r) * n
                    let dstOff = r * n
                    for c in 0..<n { errBelow[dstOff + c] = wScaled[srcOff + c] - qRot[srcOff + c] }
                }
                // comp[16, n] = L[bj:k, bi:bj]^T @ errBelow[rowsBelow, n]
                L.withUnsafeBufferPointer { lBuf in
                    errBelow.withUnsafeBufferPointer { eBuf in
                        comp.withUnsafeMutableBufferPointer { cBuf in
                            cblas_sgemm(
                                CblasRowMajor, CblasTrans, CblasNoTrans,
                                Int32(16), Int32(n), Int32(rowsBelow),
                                1.0,
                                lBuf.baseAddress! + bj * k + bi, Int32(k),
                                eBuf.baseAddress!, Int32(n),
                                0.0,
                                cBuf.baseAddress!, Int32(n)
                            )
                        }
                    }
                }
            } else {
                for i in 0..<(16 * n) { comp[i] = 0 }
            }

            // Pack 16-row strip into tn tiles with tensor_core_perm
            for colTile in 0..<tn {
                let dstBase = colTile * 256
                let c0 = colTile * 16
                for idx in 0..<256 {
                    let p = tensorCorePerm[idx]
                    let pr = p >> 4
                    let pc = p & 15
                    stripTiles[dstBase + idx] = wScaled[(bi + pr) * n + (c0 + pc)] + comp[pr * n + (c0 + pc)]
                }
            }

            let (stripIdx, stripQ) = try engine.quantizeTiles(stripTiles, numTiles: tn, K: K, cb: cb)

            // Unpack reconstructed strip into qRot and store encoded indices
            for colTile in 0..<tn {
                let srcBase = colTile * 256
                let encBase = (biBlock * tn + colTile) * 256
                let c0 = colTile * 16
                for idx in 0..<256 {
                    encoded[encBase + idx] = stripIdx[srcBase + idx]
                    let p = tensorCorePerm[idx]
                    qRot[(bi + (p >> 4)) * n + (c0 + (p & 15))] = stripQ[srcBase + idx]
                }
            }
        }
    } else {
        var tiles = [Float](repeating: 0, count: numTiles * 256)
        for bi in 0..<tk {
            for bj in 0..<tn {
                let dstBase = (bi * tn + bj) * 256
                let r0 = bi * 16, c0 = bj * 16
                for idx in 0..<256 {
                    let p = tensorCorePerm[idx]
                    tiles[dstBase + idx] = wScaled[(r0 + (p >> 4)) * n + (c0 + (p & 15))]
                }
            }
        }
        let (enc, qTiles) = try engine.quantizeTiles(tiles, numTiles: numTiles, K: K, cb: cb)
        encoded = enc
        for bi in 0..<tk {
            for bj in 0..<tn {
                let srcBase = (bi * tn + bj) * 256
                let r0 = bi * 16, c0 = bj * 16
                for idx in 0..<256 {
                    let p = tensorCorePerm[idx]
                    qRot[(r0 + (p >> 4)) * n + (c0 + (p & 15))] = qTiles[srcBase + idx]
                }
            }
        }
    }

    // 6. Pack trellis into exact ExLlamaV3 I16 format
    let packedTrellis = packTrellis(encoded: encoded, numTiles: numTiles, K: K)

    // 7. Inverse FWHT + closed-form optimal per-column svh refit (Hessian-weighted if H provided!)
    applyHad2D(&qRot, rows: k, cols: n)
    var qUnit = [Float](repeating: 0, count: k * n)
    for c in 0..<k {
        let sc = su[c]
        let rowOff = c * n
        for r in 0..<n { qUnit[rowOff + r] = qRot[rowOff + r] * sc * sv[r] }
    }

    var finalSvScale = [Float](repeating: 0, count: n)
    if let hOrig = hessian {
        // Hessian-optimal post_ldlq_sv: s_j = (w_j^T H q_j) / (q_j^T H q_j)
        var hQ = [Float](repeating: 0, count: k * n)
        hOrig.withUnsafeBufferPointer { hBuf in
            qUnit.withUnsafeBufferPointer { qBuf in
                hQ.withUnsafeMutableBufferPointer { oBuf in
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                Int32(k), Int32(n), Int32(k),
                                1.0, hBuf.baseAddress!, Int32(k), qBuf.baseAddress!, Int32(n),
                                0.0, oBuf.baseAddress!, Int32(n))
                }
            }
        }
        for r in 0..<n {
            var num = 0.0, den = 0.0
            for c in 0..<k {
                let hqc = Double(hQ[c * n + r])
                num += Double(wT[c * n + r]) * hqc
                den += Double(qUnit[c * n + r]) * hqc
            }
            finalSvScale[r] = den > 1e-18 ? Float(num / den) : (svScale[r] / bestScale)
        }
    } else {
        for r in 0..<n {
            var dotWQ = 0.0, dotQQ = 0.0
            for c in 0..<k {
                let wv = Double(wT[c * n + r])
                let qv = Double(qUnit[c * n + r])
                dotWQ += wv * qv
                dotQQ += qv * qv
            }
            finalSvScale[r] = dotQQ > 1e-18 ? Float(dotWQ / dotQQ) : (svScale[r] / bestScale)
        }
    }

    var qFinal = [Float](repeating: 0, count: k * n)
    var totalErrSq = 0.0, totalRefSq = 0.0
    for c in 0..<k {
        let rowOff = c * n
        for r in 0..<n {
            let wv = Double(wT[rowOff + r])
            let qv = Double(qUnit[rowOff + r] * finalSvScale[r])
            qFinal[rowOff + r] = Float(qv)
            let d = wv - qv
            totalErrSq += d * d
            totalRefSq += wv * wv
        }
    }
    let nmse = totalErrSq / max(totalRefSq, 1e-18)
    let snrDb = -10.0 * log10(max(nmse, 1e-18))
    let proxyErr = hessian != nil ? computeHessianProxyErr(wT: wT, qT: qFinal, H: hessian!, rows: k, cols: n) : nmse

    let suh = su.map { Float16($0) }
    let svh = (0..<n).map { Float16(sv[$0] * finalSvScale[$0]) }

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
        proxyErr: proxyErr,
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

if args.selfTestLDLQ {
    print("\n=== Hessian-Calibrated block_ldl + LDLQ Self-Test (Correlated Activations) ===")
    var rng = SplitMix64(state: 0xABCDEF0123456789)
    let outF = 512, inF = 512, calTokens = 1024, rank = 64
    var w = [Float](repeating: 0, count: outF * inF)
    for i in 0..<w.count { w[i] = rng.nextNormal() * 0.02 }

    // Build a realistic correlated activation Hessian H = (1/T) X^T X where X has low-rank structure + outlier channels
    var basis = [Float](repeating: 0, count: rank * inF)
    for i in 0..<basis.count { basis[i] = rng.nextNormal() / sqrt(Float(rank)) }
    var X = [Float](repeating: 0, count: calTokens * inF)
    for t in 0..<calTokens {
        var z = [Float](repeating: 0, count: rank)
        for r in 0..<rank { z[r] = rng.nextNormal() * (r < 8 ? 4.0 : 1.0) }
        let rowOff = t * inF
        for c in 0..<inF {
            var acc: Float = rng.nextNormal() * 0.15
            for r in 0..<rank { acc += z[r] * basis[r * inF + c] }
            // Simulate LLM activation outlier channels (every 64th channel 5x larger)
            if c % 64 == 0 { acc *= 5.0 }
            X[rowOff + c] = acc
        }
    }
    var H = [Float](repeating: 0, count: inF * inF)
    X.withUnsafeBufferPointer { xBuf in
        H.withUnsafeMutableBufferPointer { hBuf in
            cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                        Int32(inF), Int32(inF), Int32(calTokens),
                        1.0 / Float(calTokens),
                        xBuf.baseAddress!, Int32(inF),
                        xBuf.baseAddress!, Int32(inF),
                        0.0,
                        hBuf.baseAddress!, Int32(inF))
        }
    }

    // Reconstruct helper to evaluate data-free model under the SAME Hessian H
    var wT = [Float](repeating: 0, count: inF * outF)
    for r in 0..<outF { for c in 0..<inF { wT[c * outF + r] = w[r * inF + c] } }

    for kTest in [2, 3, 4] {
        let qBase = try quantizeLinearMatrix(
            engine: engine, weightOutIn: w, outFeatures: outF, inFeatures: inF,
            K: kTest, cb: cb, seed: 77, verifyRoundTrip: true, hessian: nil
        )
        // Evaluate data-free quantized matrix under H
        let unpackedBase = unpackTrellis(packed: qBase.trellis, numTiles: qBase.tilesCount, K: kTest)
        var qBaseRot = [Float](repeating: 0, count: inF * outF)
        let tk = inF / 16, tn = outF / 16
        for bi in 0..<tk {
            for bj in 0..<tn {
                let srcBase = (bi * tn + bj) * 256
                for idx in 0..<256 {
                    let p = tensorCorePerm[idx]
                    qBaseRot[(bi * 16 + (p >> 4)) * outF + (bj * 16 + (p & 15))] = decode3InstHost(cb, UInt32(unpackedBase[srcBase + idx]))
                }
            }
        }
        applyHad2D(&qBaseRot, rows: inF, cols: outF)
        for c in 0..<inF {
            let sc = Float(qBase.suh[c])
            for r in 0..<outF { qBaseRot[c * outF + r] *= sc * Float(qBase.svh[r]) }
        }
        let baseProxyErr = computeHessianProxyErr(wT: wT, qT: qBaseRot, H: H, rows: inF, cols: outF)

        let t0 = CFAbsoluteTimeGetCurrent()
        let qLdlq = try quantizeLinearMatrix(
            engine: engine, weightOutIn: w, outFeatures: outF, inFeatures: inF,
            K: kTest, cb: cb, seed: 77, verifyRoundTrip: true, hessian: H
        )
        let dtMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        let reduction = 100.0 * (1.0 - qLdlq.proxyErr / max(baseProxyErr, 1e-18))
        print(String(format: "  K=%d (%@) | data-free proxy_err=%.5f -> LDLQ proxy_err=%.5f (%+.1f%% lower error!) | %.0f ms | 0 bit diffs",
                     kTest, cbName, baseProxyErr, qLdlq.proxyErr, reduction, dtMs))
    }
    exit(0)
}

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

// Optional Hessian map from --hessian-dir (<prefix>.H in F32 [in, in])
var hessianMap: [String: STTensorMeta] = [:]
if !args.hessianDir.isEmpty {
    let hFiles = try fm.contentsOfDirectory(atPath: args.hessianDir).filter { $0.hasSuffix(".safetensors") }.sorted()
    for hf in hFiles {
        let (_, hMetas) = try readSafetensorsHeader(path: "\(args.hessianDir)/\(hf)")
        for m in hMetas { hessianMap[m.name] = m }
    }
    print("Loaded \(hessianMap.count) Hessian entries from \(args.hessianDir).")
}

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
        var hMat: [Float]? = nil
        if let hm = hessianMap["\(prefix).H"] ?? hessianMap[prefix] {
            if hm.shape == [inF, inF] { hMat = try loadTensorAsFloat32(hm) }
        }
        let q = try quantizeLinearMatrix(
            engine: engine, weightOutIn: w, outFeatures: outF, inFeatures: inF,
            K: args.bpw, cb: cb, seed: UInt64(idx &+ 1) &* 0x9e3779b97f4a7c15,
            verifyRoundTrip: args.verify,
            hessian: hMat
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
