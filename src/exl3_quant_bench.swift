import Foundation
import Metal

// Bit-exactness verifier & 4,608-tile benchmark for the Metal port of exl3-fast-quant.
// Build & run:
//   swiftc -O tools/exl3_quant_bench.swift -framework Metal -framework Foundation -o build/exl3_quant_bench
//   ./build/exl3_quant_bench

// MARK: - Independent CPU Float16 Reference (exact EXL3 Viterbi trellis)

@inline(__always)
func f16FromBits(_ bits: UInt16) -> Float16 { Float16(bitPattern: bits) }

@inline(__always)
func decodeMcg(_ idx: UInt32) -> Float16 {
    var x = idx &* 0xCBAC1FED
    x = (x & 0x8fff8fff) ^ 0x3b603b60
    let lo = f16FromBits(UInt16(truncatingIfNeeded: x))
    let hi = f16FromBits(UInt16(truncatingIfNeeded: x >> 16))
    return lo + hi
}

@inline(__always)
func decodeMul1(_ idx: UInt32) -> Float16 {
    let x = idx &* 0x83DCD12D
    let sum = (x & 0xff) + ((x >> 8) & 0xff) + ((x >> 16) & 0xff) + (x >> 24) + 0x6400
    let h = f16FromBits(UInt16(truncatingIfNeeded: sum))
    let kInv = f16FromBits(0x1eee)
    let kBias = f16FromBits(0xc931)
    return h.addingProduct(kInv, kBias) // wait: h * kInv + kBias -> kBias.addingProduct(h, kInv)
}

@inline(__always)
func decodeMul1Exact(_ idx: UInt32) -> Float16 {
    let x = idx &* 0x83DCD12D
    let sum = (x & 0xff) + ((x >> 8) & 0xff) + ((x >> 16) & 0xff) + (x >> 24) + 0x6400
    let h = f16FromBits(UInt16(truncatingIfNeeded: sum))
    let kInv = f16FromBits(0x1eee)
    let kBias = f16FromBits(0xc931)
    return kBias.addingProduct(h, kInv)
}

@inline(__always)
func decode3Inst(_ cb: Int, _ idx: UInt32) -> Float16 {
    cb == 1 ? decodeMcg(idx) : decodeMul1Exact(idx)
}

func cpuQuantizeTile(input: [Float], K: Int, cb: Int, numThreads: Int) -> ([UInt16], [Float]) {
    let H_INF = f16FromBits(0x7c00)
    let Kr = 16 - K
    let maxQ = 1 << K
    let edges = 65536 >> K
    let inEdgeStep = edges >> K

    let tile = input.map { Float16($0) }
    var tempCosts = [Float16](repeating: 0, count: edges)
    var tempCostsInc = [Float16](repeating: 0, count: edges)
    var tempEdges = [UInt8](repeating: 0, count: 256 * edges)

    func forward(roll: Int, preState: Int) {
        for i in 0..<256 {
            let ri = (i + roll) & 255
            swap(&tempCosts, &tempCostsInc)
            let w = tile[ri]
            let rowOff = ri * edges
            for outEdge in 0..<edges {
                var inEdge = outEdge >> K
                var minErr = H_INF
                var minK: UInt8 = 0
                for k in 0..<maxQ {
                    let state = UInt32((k << Kr) | outEdge)
                    let dec = decode3Inst(cb, state)
                    let dh = dec - w
                    let err: Float16
                    if i == 0 {
                        if preState >= 0 && inEdge != preState {
                            err = H_INF
                        } else {
                            err = dh * dh
                        }
                    } else {
                        err = tempCostsInc[inEdge].addingProduct(dh, dh)
                    }
                    if k == 0 || err < minErr {
                        minErr = err
                        minK = UInt8(k)
                    }
                    inEdge += inEdgeStep
                }
                tempCosts[outEdge] = minErr
                tempEdges[rowOff + outEdge] = minK
            }
        }
    }

    // Match the exact GPU simd-reduction tie-breaking order
    func argminCost() -> Int {
        let numSimds = numThreads >> 5
        var shMin = [Float16](repeating: H_INF, count: 32)
        var shIdx = [Int](repeating: -1, count: 32)
        for simd in 0..<numSimds {
            var laneMin = [Float16](repeating: H_INF, count: 32)
            var laneIdx = [Int](repeating: -1, count: 32)
            for lane in 0..<32 {
                let tid = simd * 32 + lane
                var lm = H_INF
                var li = -1
                var e = tid
                while e < edges {
                    let v = tempCosts[e]
                    if v < lm { lm = v; li = e }
                    e += numThreads
                }
                laneMin[lane] = lm
                laneIdx[lane] = li
            }
            var offset = 16
            while offset > 0 {
                for lane in 0..<offset {
                    if laneMin[lane + offset] < laneMin[lane] {
                        laneMin[lane] = laneMin[lane + offset]
                        laneIdx[lane] = laneIdx[lane + offset]
                    }
                }
                offset >>= 1
            }
            shMin[simd] = laneMin[0]
            shIdx[simd] = laneIdx[0]
        }
        var offset = 16
        while offset > 0 {
            for lane in 0..<offset {
                if shMin[lane + offset] < shMin[lane] {
                    shMin[lane] = shMin[lane + offset]
                    shIdx[lane] = shIdx[lane + offset]
                }
            }
            offset >>= 1
        }
        return shIdx[0] < 0 ? 0 : shIdx[0]
    }

    func backward(roll: Int, write: Bool, startEdge: Int) -> (Int, [UInt16], [Float]) {
        var edge = startEdge
        var outIdx = [UInt16](repeating: 0, count: 256)
        var outVal = [Float](repeating: 0, count: 256)
        for i in stride(from: 255, through: 0, by: -1) {
            let ri = (i + roll) & 255
            let k = Int(tempEdges[ri * edges + edge])
            let prevEdge = (k << (16 - 2 * K)) | (edge >> K)
            let encoded = UInt16((k << Kr) | edge)
            edge = prevEdge
            if write {
                outIdx[ri] = encoded
                outVal[ri] = Float(decode3Inst(cb, UInt32(encoded)))
            } else if ri == 0 {
                break
            }
        }
        return (edge, outIdx, outVal)
    }

    forward(roll: 128, preState: -1)
    let (endState, _, _) = backward(roll: 128, write: false, startEdge: argminCost())
    forward(roll: 0, preState: endState)
    let (_, outIdx, outVal) = backward(roll: 0, write: true, startEdge: endState)
    return (outIdx, outVal)
}

// MARK: - Deterministic PRNG (SplitMix64 + Box-Muller)

struct SplitMix64 {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9e3779b97f4a7c15
        var z = state
        z = (z ^ (z >> 30)) &* 0xbf58476d1ce4e5b9
        z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
        return z ^ (z >> 31)
    }
    mutating func nextUniform() -> Float {
        let u = Double(next() >> 11) * (1.0 / Double(1 << 53))
        return Float(max(u, 1e-7))
    }
    mutating func nextNormal() -> Float {
        let u1 = nextUniform()
        let u2 = nextUniform()
        return sqrt(-2.0 * log(u1)) * cos(2.0 * Float.pi * u2)
    }
}

func numThreadsForK(_ K: Int) -> Int {
    switch K {
    case 1, 2, 3, 4: return 512
    case 5, 6: return 256
    case 7: return 128
    default: return 64
    }
}

func edgesBytesForK(_ K: Int) -> Int {
    let edges = 65536 >> K
    if K <= 2 { return edges >> 2 }
    if K <= 4 { return edges >> 1 }
    return edges
}

// MARK: - Main

let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
print("Device: \(device.name) (maxThreadgroupMemory: \(device.maxThreadgroupMemoryLength) B, recommendedWorkingSet: \(String(format: "%.2f", Double(device.recommendedMaxWorkingSetSize) / 1073741824.0)) GiB)")

let metalPath = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "metal/exl3_quant.metal"
let metalSrc = try String(contentsOfFile: metalPath, encoding: .utf8)
let compileOpts = MTLCompileOptions()
compileOpts.mathMode = .safe
let library = try device.makeLibrary(source: metalSrc, options: compileOpts)

func makePipeline(K: Int, cb: Int) throws -> MTLComputePipelineState {
    let name = "quantize_tiles_k\(K)_cb\(cb)"
    guard let fn = library.makeFunction(name: name) else {
        fatalError("Missing Metal kernel \(name)")
    }
    return try device.makeComputePipelineState(function: fn)
}

func runMetal(
    pipeline: MTLComputePipelineState,
    input: [Float],
    numTiles: Int,
    K: Int,
    waveSize: Int
) -> ([UInt16], [Float], Double, Int) {
    let nt = numThreadsForK(K)
    let edges = 65536 >> K
    let eb = edgesBytesForK(K)
    let batch = min(numTiles, waveSize)

    let inBuf = device.makeBuffer(bytes: input, length: numTiles * 256 * 4, options: .storageModeShared)!
    let outBuf = device.makeBuffer(length: numTiles * 256 * 4, options: .storageModeShared)!
    let idxBuf = device.makeBuffer(length: numTiles * 256 * 2, options: .storageModeShared)!
    let costBytes = (K <= 3) ? (batch * 2 * edges * 2) : 64
    let edgeBytes = batch * 256 * eb
    let costBuf = device.makeBuffer(length: costBytes, options: .storageModePrivate)!
    let edgeBuf = device.makeBuffer(length: edgeBytes, options: .storageModePrivate)!

    let t0 = CFAbsoluteTimeGetCurrent()
    var offset = 0
    while offset < numTiles {
        let cur = min(batch, numTiles - offset)
        let cmd = queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pipeline)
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
    let dtMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0

    let idxPtr = idxBuf.contents().bindMemory(to: UInt16.self, capacity: numTiles * 256)
    let outPtr = outBuf.contents().bindMemory(to: Float.self, capacity: numTiles * 256)
    let indices = Array(UnsafeBufferPointer(start: idxPtr, count: numTiles * 256))
    let values = Array(UnsafeBufferPointer(start: outPtr, count: numTiles * 256))
    let scratchBytes = costBytes + edgeBytes
    return (indices, values, dtMs, scratchBytes)
}

// --- Gate 1: Bit-exactness verification across K = 1..8, cb = 1 (mcg) & 2 (mul1) ---
print("\n=== Gate 1: Bit-Exactness Verification (Metal vs CPU Float16 Reference) ===")
var rng = SplitMix64(state: 0x123456789ABCDEF0)
// 5 adversarial + Gaussian tiles: normal, zeros, constant, alternating, extreme
var testTiles = [Float](repeating: 0, count: 5 * 256)
for i in 0..<256 { testTiles[i] = rng.nextNormal() }                      // tile 0: N(0,1)
// tile 1: all zeros
for i in 0..<256 { testTiles[2 * 256 + i] = 0.5 }                        // tile 2: constant
for i in 0..<256 { testTiles[3 * 256 + i] = (i % 2 == 0) ? 1.25 : -1.25 } // tile 3: alternating
for i in 0..<256 { testTiles[4 * 256 + i] = rng.nextNormal() * 4.0 }     // tile 4: wide/extreme

var totalCases = 0
var failedCases = 0
for cb in [1, 2] {
    let cbName = cb == 1 ? "mcg" : "mul1"
    for K in 1...8 {
        let pipe = try makePipeline(K: K, cb: cb)
        let (gpuIdx, gpuVal, _, _) = runMetal(pipeline: pipe, input: testTiles, numTiles: 5, K: K, waveSize: 5)
        let nt = numThreadsForK(K)
        var idxDiffs = 0
        var maxWDiff: Float = 0
        for t in 0..<5 {
            let slice = Array(testTiles[(t * 256)..<((t + 1) * 256)])
            let (refIdx, refVal) = cpuQuantizeTile(input: slice, K: K, cb: cb, numThreads: nt)
            for j in 0..<256 {
                let gi = gpuIdx[t * 256 + j]
                let gv = gpuVal[t * 256 + j]
                if gi != refIdx[j] { idxDiffs += 1 }
                let d = abs(gv - refVal[j])
                if d > maxWDiff { maxWDiff = d }
            }
            totalCases += 1
        }
        if idxDiffs > 0 || maxWDiff > 0 {
            failedCases += 1
            print("  FAIL K=\(K) cb=\(cb) (\(cbName)): idx_diff=\(idxDiffs) max_w_diff=\(maxWDiff)")
        } else {
            let memKind = K >= 4 ? "tg-mem" : "dev-L2"
            print("  PASS K=\(K) cb=\(cb) (\(cbName), \(memKind)): 5/5 tiles bit-exact (idx_diff=0, max_w_diff=0.0)")
        }
    }
}
print("Gate 1 Summary: \(totalCases - failedCases * 5)/\(totalCases) tile cases passed, \(failedCases) kernel failures.")
if failedCases > 0 { exit(1) }

// --- Gate 2: 4,608-tile Throughput Benchmark (matching exl3-fast-quant Gate 1 size) ---
print("\n=== Gate 2: 4,608-Tile Throughput Benchmark (matching exl3-fast-quant) ===")
let benchTiles = 4608
var benchInput = [Float](repeating: 0, count: benchTiles * 256)
for i in 0..<benchInput.count { benchInput[i] = rng.nextNormal() }

for cb in [1, 2] {
    let cbName = cb == 1 ? "mcg" : "mul1"
    for K in [2, 3, 4] {
        let pipe = try makePipeline(K: K, cb: cb)
        let wave = (K == 2) ? 128 : 256
        // Warmup
        _ = runMetal(pipeline: pipe, input: benchInput, numTiles: 256, K: K, waveSize: wave)
        // 3 timed runs, take median
        var times: [Double] = []
        var scratchB = 0
        for _ in 0..<3 {
            let (_, _, ms, sb) = runMetal(pipeline: pipe, input: benchInput, numTiles: benchTiles, K: K, waveSize: wave)
            times.append(ms)
            scratchB = sb
        }
        times.sort()
        let medMs = times[1]
        let tps = Double(benchTiles) / (medMs / 1000.0)
        let scratchMiB = Double(scratchB) / (1024.0 * 1024.0)
        print("  K=\(K) cb=\(cbName) | 4,608 tiles | \(String(format: "%8.2f", medMs)) ms | \(String(format: "%9.1f", tps)) tiles/s | scratch \(String(format: "%.1f", scratchMiB)) MiB")
    }
}
