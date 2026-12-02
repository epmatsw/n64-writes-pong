BUILD_DIR = build
include $(N64_INST)/include/n64.mk

# Gemma-4-E2B on the Nintendo 64 (README.md, docs/engine.md): llmgemma.z64 and the host build of the
# same engine. make does not track the GEMMA_* variables: delete build/*.o when they change
# (bin/agent-cli build does).
all: llmgemma.z64

N64_CFLAGS += -DN64 -O2 -Wno-error -Wno-unused-parameter -Wno-sign-compare -Wno-unused-variable -Wno-unused-function -Wno-unknown-pragmas $(EXTRA_CFLAGS)

# first sector of the FAT32 partition in the SD card images made for the emulator (tools/sd-image.ts)
SD_PART_LBA  ?= 9437184

# fsgemma is a directory (or a link to one) with room for the 1.9 GB exported file; bin/agent-cli makes
# it (GEMMA_DIR, default build/gemma-data) and links fsgemma/model.gguf to the GGUF (GEMMA_GGUF).
# Nothing in it is committed.
#   fsgemma/prompts.json  the gate and Pong prompts as token ids (a copy of tools/gemma-prompts.json)
#   fsgemma/gemma.bin     tools/gemma-export.ts: the 2,436-token head, token rows, the weight stream
#   ../../build/gemma     the engine built for the host (the reference the N64 build is checked against)
HOSTCC ?= /usr/bin/cc
# tools/gemma-prompts.json is made by "bun tools/gemma-ref.ts prompts MODEL.gguf OUT.json" (llama-server's
# tokenizer on tools/gemma-pong-prompt.txt and the gate questions); committed so a build needs no llama.cpp
fsgemma/prompts.json: ../../tools/gemma-prompts.json
	cp $< $@
fsgemma/gemma.bin: fsgemma/prompts.json ../../tools/gemma-export.ts ../../tools/gguf.ts ../../tools/gemma4-vocab.json
	bun ../../tools/gemma-export.ts fsgemma/model.gguf $@ --vocab ../../tools/gemma4-vocab.json --prompts fsgemma/prompts.json
# -ffp-contract=off and newlib's float math (n64libm/): the host build gives the N64 ROM's bits
GEMMA_LIBM = $(wildcard n64libm/*.c)
../../build/gemma: gemma.c $(GEMMA_LIBM) n64libm/fdlibm.h n64libm/n64libm.h
	@mkdir -p ../../build
	$(HOSTCC) -O2 -ffp-contract=off -DGM_BMAX=12 -Wall -Wno-unused-function -Wno-unused-variable -o $@ gemma.c $(GEMMA_LIBM) -lm -lpthread
# the same with the ROM's stop at the closing code fence
../../build/gemma-fence: gemma.c $(GEMMA_LIBM) n64libm/fdlibm.h n64libm/n64libm.h
	@mkdir -p ../../build
	$(HOSTCC) -O2 -ffp-contract=off -DGM_STOP_FENCE -DGM_BMAX=12 -Wall -Wno-unused-function -Wno-unused-variable -o $@ gemma.c $(GEMMA_LIBM) -lm -lpthread
gemma-host: ../../build/gemma ../../build/gemma-fence fsgemma/gemma.bin
.PHONY: gemma-host
# The N64 ROM (gemma.c + gemma_n64.inc): weights from sd:/n64-llm/gemma.bin. GEMMA_FILE picks the
# exported file put on the image (gemma.bin, or a cut-down test file made with --layers N, e.g.
# gemma-l2.bin); GEMMA_PROMPT the prompt (fsgemma/prompts.json) baked into rom:/prompt.bin.
# make does not track these variables: agent-cli deletes the objects before each build.
GEMMA_FILE   ?= gemma.bin
GEMMA_PROMPT ?= max
GEMMA_STEPS  ?= 8
GEMMA_CTX    ?= 256
GEMMA_WIN    ?= 0
GEMMA_BATCH  ?= 4
GEMMA_K      ?= 0
GEMMA_NOUT   ?= 1
GEMMA_CFLAGS ?=
GEMMA_STAGES ?= 3
fsgemma/gemma-l%.bin: fsgemma/prompts.json ../../tools/gemma-export.ts ../../tools/gguf.ts ../../tools/gemma4-vocab.json
	bun ../../tools/gemma-export.ts fsgemma/model.gguf $@ --vocab ../../tools/gemma4-vocab.json --prompts fsgemma/prompts.json --layers $*
fsgemma/dfs/prompt.bin: fsgemma/prompts.json ../../tools/gemma-ref.ts FORCE
	@mkdir -p fsgemma/dfs
	bun ../../tools/gemma-ref.ts promptbin fsgemma/prompts.json $(GEMMA_PROMPT) $@
FORCE:
.PHONY: FORCE
$(BUILD_DIR)/llmgemma.dfs: N64_MKDFS_ROOT = fsgemma/dfs
# rom:/hashes.bin: the divergence alarm's table (GEMMA_HASHES=FILE from tools/gemma-hashes.ts; none: off)
GEMMA_HASHES ?=
fsgemma/dfs/hashes.bin: FORCE
	@if [ -n "$(GEMMA_HASHES)" ]; then cp "$(GEMMA_HASHES)" $@; else printf 'none' > $@; fi
$(BUILD_DIR)/llmgemma.dfs: fsgemma/dfs/prompt.bin fsgemma/dfs/hashes.bin
$(BUILD_DIR)/gemma.o: N64_CFLAGS += -DGM_STEPS=$(GEMMA_STEPS) -DGM_CTX=$(GEMMA_CTX) -DGM_WIN=$(GEMMA_WIN) -DGM_BMAX=$(GEMMA_BATCH) -DGM_K=$(GEMMA_K) -DGM_NOUT=$(GEMMA_NOUT) $(GEMMA_CFLAGS)
$(BUILD_DIR)/gemma.o: gemma_n64.inc gemma_ckpt.inc sc64sd.h pifast.h rspmm_gemma.h
$(BUILD_DIR)/rspmm_gemma.o: N64_CFLAGS += -DMM_SLOTS=$(GEMMA_STAGES)
$(BUILD_DIR)/rspmm_gemma.o: rspmm.c rspmm_gemma.h
$(BUILD_DIR)/llmgemma.elf: $(BUILD_DIR)/gemma.o $(BUILD_DIR)/rspmm_gemma.o $(BUILD_DIR)/rsp_matmul.o
llmgemma.z64: N64_ROM_TITLE = "n64-llm Gemma"
llmgemma.z64: $(BUILD_DIR)/llmgemma.dfs
# the SD card image for bin/gopher64-llm --sd-image (sparse; lives next to the file)
# fsgemma/gemma-mtp.bin: the MTP drafter (tools/gemma-mtp-export.ts), read by builds with GEMMA_K > 0
GEMMA_MTP_GGUF ?= ../../models/mtp-gemma-4-E2B-it.gguf
fsgemma/gemma-mtp.bin: ../../tools/gemma-mtp-export.ts ../../tools/gguf.ts ../../tools/gemma4-vocab.json
	bun ../../tools/gemma-mtp-export.ts "$(GEMMA_MTP_GGUF)" $@ --vocab ../../tools/gemma4-vocab.json
# fsgemma/gemma-ckpt.bin: 16 MB of zeros, the checkpoint file (two 8 MB slots), made on the host so
# that the ROM never creates or grows a file on the card (only rewrites sectors of this one)
fsgemma/gemma-ckpt.bin:
	head -c 16777216 /dev/zero > $@
# fsgemma/gemma-out.txt: 64 KB of spaces, the output file the ROM rewrites in place (gemma_ckpt.inc)
fsgemma/gemma-out.txt:
	head -c 65536 /dev/zero | tr '\0' ' ' > $@
fsgemma/%-sd.img: fsgemma/%.bin fsgemma/gemma-mtp.bin fsgemma/gemma-ckpt.bin fsgemma/gemma-out.txt ../../tools/sd-image.ts
	bun ../../tools/sd-image.ts $@ $(SD_PART_LBA) fsgemma/$*.bin:/n64-llm/gemma.bin fsgemma/gemma-mtp.bin:/n64-llm/gemma-mtp.bin fsgemma/gemma-ckpt.bin:/n64-llm/gemma-ckpt.bin fsgemma/gemma-out.txt:/n64-llm/gemma-out.txt

clean:
	rm -rf $(BUILD_DIR) *.z64

-include $(wildcard $(BUILD_DIR)/*.d)
.PHONY: all clean
