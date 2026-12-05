SWIFTC ?= swiftc
SWIFT_FLAGS ?= -O -framework Metal -framework Foundation -framework Accelerate

.PHONY: all bench cli verify clean

all: build/exl3-quant-bench build/exl3-metal-quant build/exl3-verify-checkpoint build/libexl3_metal.dylib

build:
	@mkdir -p build

build/exl3-quant-bench: src/exl3_quant_bench.swift | build
	$(SWIFTC) $(SWIFT_FLAGS) src/exl3_quant_bench.swift -o build/exl3-quant-bench

build/exl3-metal-quant: src/exl3_metal_quant.swift | build
	$(SWIFTC) $(SWIFT_FLAGS) src/exl3_metal_quant.swift -o build/exl3-metal-quant

build/exl3-verify-checkpoint: src/exl3_verify_checkpoint.swift | build
	$(SWIFTC) $(SWIFT_FLAGS) src/exl3_verify_checkpoint.swift -o build/exl3-verify-checkpoint

build/libexl3_metal.dylib: src/exl3_metal_capi.swift | build
	$(SWIFTC) -O -emit-library -framework Metal -framework Foundation src/exl3_metal_capi.swift -o build/libexl3_metal.dylib

bench: build/exl3-quant-bench
	./build/exl3-quant-bench metal/exl3_quant.metal

verify: bench

cli: build/exl3-metal-quant

clean:
	rm -rf build
