import Foundation

// Independent ExLlamaV3 LinearEXL3.forward(x) checkpoint verifier.
// Reads an EXL3 safetensors file produced by exl3-metal-quant and compares
//   y_exl3 = had_r_128(had_r_128(x * suh) @ unpack_and_decode(trellis)) * svh
// against the original BF16/F16/F32 safetensors weights
//   y_ref  = x @ W^T
// across every quantized linear layer.
//
// Usage:
//   exl3-verify-checkpoint --ref <hf_dir> --exl3 <exl3_dir>

struct STMeta {
    let name: String
    let dtype: String
    let shape: [Int]
    let dataStart: Int
    let dataEnd: Int
    let shardPath: String
    let headerLen: Int
}

func loadAllMetas(dir: String) throws -> [String: STMeta] {
    let fm = FileManager.default
    let files = try fm.contentsOfDirectory(atPath: dir).filter { $0.hasSuffix(".safetensors") }.sorted()
    var map: [String: STMeta] = [:]
    for f in files {
        let path = "\(dir)/\(f)"
        let fh = try FileHandle(forReadingFrom: URL(fileURLWithPath: path))
        defer { try? fh.close() }
        let lenData = try fh.read(upToCount: 8)!
        let hdrLen = Int(lenData.withUnsafeBytes { $0.load(as: UInt64.self) })
        let hdrData = try fh.read(upToCount: hdrLen)!
        let obj = try JSONSerialization.jsonObject(with: hdrData) as! [String: Any]
        for (k, v) in obj where k != "__metadata__" {
            guard let d = v as? [String: Any],
                  let dtype = d["dtype"] as? String,
                  let shape = d["shape"] as? [Int],
                  let offs = d["data_offsets"] as? [Int], offs.count == 2 else { continue }
            map[k] = STMeta(name: k, dtype: dtype, shape: shape,
                            dataStart: offs[0], dataEnd: offs[1],
                            shardPath: path, headerLen: hdrLen)
        }
    }
    return map
}

func readRaw(_ m: STMeta) throws -> Data {
    let fh = try FileHandle(forReadingFrom: URL(fileURLWithPath: m.shardPath))
    defer { try? fh.close() }
    try fh.seek(toOffset: UInt64(8 + m.headerLen + m.dataStart))
    return try fh.read(upToCount: m.dataEnd - m.dataStart)!
}

func readFloat32(_ m: STMeta) throws -> [Float] {
    let raw = try readRaw(m)
    let count = m.shape.reduce(1, *)
    var out = [Float](repeating: 0, count: count)
    raw.withUnsafeBytes { buf in
        switch m.dtype {
        case "BF16":
            let p = buf.bindMemory(to: UInt16.self)
            for i in 0..<count { out[i] = Float(bitPattern: UInt32(p[i]) << 16) }
        case "F16":
            let p = buf.bindMemory(to: UInt16.self)
            for i in 0..<count { out[i] = Float(Float16(bitPattern: p[i])) }
        case "F32":
            let p = buf.bindMemory(to: Float.self)
            for i in 0..<count { out[i] = p[i] }
        default: break
        }
    }
    return out
}

func readInt16(_ m: STMeta) throws -> [Int16] {
    let raw = try readRaw(m)
    let count = m.shape.reduce(1, *)
    return raw.withUnsafeBytes { Array($0.bindMemory(to: Int16.self).prefix(count)) }
}

let tcPerm: [Int] = {
    var p = [Int](repeating: 0, count: 256)
    for t in 0..<32 {
        let r0 = (t % 4) * 2, r1 = r0 + 1, r2 = r0 + 8, r3 = r0 + 9
        let c0 = t / 4, c1 = c0 + 8
        p[t * 8 + 0] = r0 * 16 + c0; p[t * 8 + 1] = r1 * 16 + c0
        p[t * 8 + 2] = r2 * 16 + c0; p[t * 8 + 3] = r3 * 16 + c0
        p[t * 8 + 4] = r0 * 16 + c1; p[t * 8 + 5] = r1 * 16 + c1
        p[t * 8 + 6] = r2 * 16 + c1; p[t * 8 + 7] = r3 * 16 + c1
    }
    return p
}()

@inline(__always)
func decodeEXL3(_ cb: Int, _ idx: UInt32) -> Float {
    if cb == 1 {
        var x = idx &* 0xCBAC1FED
        x = (x & 0x8fff8fff) ^ 0x3b603b60
        return Float(Float16(bitPattern: UInt16(truncatingIfNeeded: x)) + Float16(bitPattern: UInt16(truncatingIfNeeded: x >> 16)))
    } else {
        let x = idx &* 0x83DCD12D
        let sum = (x & 0xff) + ((x >> 8) & 0xff) + ((x >> 16) & 0xff) + (x >> 24) + 0x6400
        let h = Float16(bitPattern: UInt16(truncatingIfNeeded: sum))
        return Float(Float16(bitPattern: 0xc931).addingProduct(h, Float16(bitPattern: 0x1eee)))
    }
}

func hadR128(_ v: [Float]) -> [Float] {
    var out = v
    let n = out.count
    let scale: Float = 1.0 / sqrt(128.0)
    out.withUnsafeMutableBufferPointer { buf in
        let base = buf.baseAddress!
        var off = 0
        while off < n {
            let p = base + off
            var h = 1
            while h < 128 {
                let step = h << 1
                var i = 0
                while i < 128 {
                    for j in i..<(i + h) {
                        let a = p[j], b = p[j + h]
                        p[j] = a + b; p[j + h] = a - b
                    }
                    i += step
                }
                h = step
            }
            for j in 0..<128 { p[j] *= scale }
            off += 128
        }
    }
    return out
}

func reconstructQ(trellis: [Int16], inF: Int, outF: Int, K: Int, cb: Int) -> [Float] {
    let tk = inF / 16, tn = outF / 16
    let packedSize = 16 * K
    let mask: UInt32 = (1 << K) - 1
    var Q = [Float](repeating: 0, count: inF * outF)
    var sPacked = [UInt16](repeating: 0, count: packedSize)
    var bits = [UInt32](repeating: 0, count: 256)

    for bi in 0..<tk {
        for bj in 0..<tn {
            let baseIn = (bi * tn + bj) * packedSize
            for p in stride(from: 0, to: packedSize, by: 2) {
                sPacked[p] = UInt16(bitPattern: trellis[baseIn + p + 1])
                sPacked[p + 1] = UInt16(bitPattern: trellis[baseIn + p])
            }
            for span in 0..<16 {
                var i = 16 * span, j = K * span, k = 0
                var buf: UInt32 = 0
                for _ in 0..<16 {
                    if k < K { buf = (buf << 16) | UInt32(sPacked[j]); j += 1; k += 16 }
                    k -= K
                    bits[i] = (buf >> k) & mask
                    i += 1
                }
            }
            var state: UInt32 = 0
            for i in 0..<256 { state = ((state << K) | bits[i]) & 0xFFFF }
            let r0 = bi * 16, c0 = bj * 16
            for i in 0..<256 {
                state = ((state << K) | bits[i]) & 0xFFFF
                let p = tcPerm[i]
                Q[(r0 + (p >> 4)) * outF + (c0 + (p & 15))] = decodeEXL3(cb, state)
            }
        }
    }
    return Q
}

// Parse args
var refDir = "", exl3Dir = ""
let args = CommandLine.arguments
for i in 1..<args.count {
    if args[i] == "--ref", i + 1 < args.count { refDir = args[i + 1] }
    if args[i] == "--exl3", i + 1 < args.count { exl3Dir = args[i + 1] }
}
guard !refDir.isEmpty && !exl3Dir.isEmpty else {
    print("Usage: exl3-verify-checkpoint --ref <hf_dir> --exl3 <exl3_dir>")
    exit(2)
}

let refMap = try loadAllMetas(dir: refDir)
let exl3Map = try loadAllMetas(dir: exl3Dir)

let trellisNames = exl3Map.keys.filter { $0.hasSuffix(".trellis") }.sorted()
guard !trellisNames.isEmpty else { fatalError("No .trellis tensors found in \(exl3Dir)") }
print("Verifying \(trellisNames.count) EXL3 linear layers via exact LinearEXL3.forward(x)...")

var minCos = 1.0, maxRelErr = 0.0, sumCos = 0.0
var failures = 0

for (idx, tName) in trellisNames.enumerated() {
    let prefix = String(tName.dropLast(".trellis".count))
    guard let tMeta = exl3Map[tName],
          let suhMeta = exl3Map["\(prefix).suh"],
          let svhMeta = exl3Map["\(prefix).svh"],
          let refMeta = refMap["\(prefix).weight"] else {
        print("  FAIL missing paired tensors for \(prefix)")
        failures += 1
        continue
    }
    let cb = exl3Map["\(prefix).mul1"] != nil ? 2 : 1
    let inF = suhMeta.shape[0]
    let outF = svhMeta.shape[0]
    let K = tMeta.shape[2] / 16
    guard tMeta.shape == [inF / 16, outF / 16, 16 * K],
          inF % 128 == 0, outF % 128 == 0 else {
        print("  FAIL invalid EXL3 shape for \(prefix): \(tMeta.shape)")
        failures += 1
        continue
    }

    let trellis = try readInt16(tMeta)
    let suh = try readFloat32(suhMeta)
    let svh = try readFloat32(svhMeta)
    let wRef = try readFloat32(refMeta) // [outF, inF]
    let Q = reconstructQ(trellis: trellis, inF: inF, outF: outF, K: K, cb: cb)

    // Deterministic test activation vector x [inF]
    var x = [Float](repeating: 0, count: inF)
    var st: UInt64 = UInt64(idx &+ 1) &* 0x9e3779b97f4a7c15
    for i in 0..<inF {
        st &+= 0x9e3779b97f4a7c15
        var z = st
        z = (z ^ (z >> 30)) &* 0xbf58476d1ce4e5b9
        z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
        x[i] = Float(Int64(bitPattern: z ^ (z >> 31)) >> 40) * 1e-7
    }

    // Exact LinearEXL3.forward(x): y = had_r_128(had_r_128(x * suh) @ Q) * svh
    let xScaled = (0..<inF).map { x[$0] * suh[$0] }
    let xh = hadR128(xScaled)
    var yTmp = [Float](repeating: 0, count: outF)
    for i in 0..<inF {
        let xi = xh[i]
        let rowOff = i * outF
        for j in 0..<outF { yTmp[j] += xi * Q[rowOff + j] }
    }
    let yHad = hadR128(yTmp)
    let yExl3 = (0..<outF).map { yHad[$0] * svh[$0] }

    // Reference y_ref = x @ W_ref^T
    var yRef = [Float](repeating: 0, count: outF)
    for j in 0..<outF {
        var acc: Float = 0
        let rowOff = j * inF
        for i in 0..<inF { acc += x[i] * wRef[rowOff + i] }
        yRef[j] = acc
    }

    var dot = 0.0, nA = 0.0, nB = 0.0, errSq = 0.0
    for j in 0..<outF {
        let a = Double(yRef[j]), b = Double(yExl3[j])
        dot += a * b; nA += a * a; nB += b * b
        errSq += (a - b) * (a - b)
    }
    let cosSim = dot / max(sqrt(nA * nB), 1e-18)
    let relErr = sqrt(errSq / max(nA, 1e-18))
    minCos = min(minCos, cosSim)
    maxRelErr = max(maxRelErr, relErr)
    sumCos += cosSim
    if cosSim < 0.99 {
        print("  FAIL \(prefix): cos=\(String(format: "%.5f", cosSim)) relErr=\(String(format: "%.5f", relErr))")
        failures += 1
    }
}

let meanCos = sumCos / Double(trellisNames.count)
print(String(format: "\nResult: %d/%d layers passed | mean cos=%.6f | min cos=%.6f | max relL2=%.5f",
             trellisNames.count - failures, trellisNames.count, meanCos, minCos, maxRelErr))
if failures > 0 { exit(1) }
