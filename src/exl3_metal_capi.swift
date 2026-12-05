import Foundation
import Metal

// C ABI shared library (`libexl3_metal.dylib`) exposing the bit-exact Metal EXL3
// `quantize_tiles` Viterbi trellis kernel to Python (`ctypes`), C/C++, or Rust.

private final class MetalQuantState {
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
}

private var gState: MetalQuantState?

/// Initialize Metal device & compile `exl3_quant.metal` with `mathMode = .safe`.
/// Returns 0 on success, non-zero on failure.
@_cdecl("exl3_metal_init")
public func exl3_metal_init(_ metalPathC: UnsafePointer<CChar>?) -> Int32 {
    guard let cstr = metalPathC else { return -1 }
    let path = String(cString: cstr)
    do {
        gState = try MetalQuantState(metalPath: path)
        return 0
    } catch {
        fputs("exl3_metal_init error: \(error)\n", stderr)
        return -2
    }
}

/// Quantize `numTiles` tiles (each 256 floats) at bitwidth `K` (1..8) and codebook `cb` (1=mcg, 2=mul1).
/// Writes reconstructed `outTiles` (`numTiles * 256` floats) and `outIndices` (`numTiles * 256` uint16).
/// Returns 0 on success, non-zero on failure.
@_cdecl("exl3_metal_quantize_tiles")
public func exl3_metal_quantize_tiles(
    _ inTiles: UnsafePointer<Float>?,
    _ outTiles: UnsafeMutablePointer<Float>?,
    _ outIndices: UnsafeMutablePointer<UInt16>?,
    _ numTiles: Int32,
    _ K: Int32,
    _ cb: Int32
) -> Int32 {
    guard let state = gState,
          let inPtr = inTiles, let outPtr = outTiles, let idxPtr = outIndices,
          numTiles > 0, (1...8).contains(K), (1...2).contains(cb) else {
        return -1
    }
    let nTiles = Int(numTiles)
    let kInt = Int(K)
    let cbInt = Int(cb)
    let nt: Int
    switch kInt {
    case 1, 2, 3, 4: nt = 512
    case 5, 6: nt = 256
    case 7: nt = 128
    default: nt = 64
    }
    let edges = 65536 >> kInt
    let eb = (kInt <= 2) ? (edges >> 2) : (kInt <= 4) ? (edges >> 1) : edges
    let wave = (kInt <= 2) ? 128 : 256
    let batch = min(nTiles, wave)

    do {
        let pipe = try state.pipeline(K: kInt, cb: cbInt)
        let inBuf = state.device.makeBuffer(bytes: inPtr, length: nTiles * 256 * 4, options: .storageModeShared)!
        let outBuf = state.device.makeBuffer(length: nTiles * 256 * 4, options: .storageModeShared)!
        let idxBuf = state.device.makeBuffer(length: nTiles * 256 * 2, options: .storageModeShared)!
        let costBytes = (kInt <= 3) ? (batch * 2 * edges * 2) : 64
        let edgeBytes = batch * 256 * eb
        let costBuf = state.device.makeBuffer(length: costBytes, options: .storageModePrivate)!
        let edgeBuf = state.device.makeBuffer(length: edgeBytes, options: .storageModePrivate)!

        var offset = 0
        while offset < nTiles {
            let cur = min(batch, nTiles - offset)
            let cmd = state.queue.makeCommandBuffer()!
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

        memcpy(outPtr, outBuf.contents(), nTiles * 256 * 4)
        memcpy(idxPtr, idxBuf.contents(), nTiles * 256 * 2)
        return 0
    } catch {
        fputs("exl3_metal_quantize_tiles error: \(error)\n", stderr)
        return -3
    }
}
