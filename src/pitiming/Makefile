BUILD_DIR = build
include $(N64_INST)/include/n64.mk

# Size of rom:/pidata.bin in MB (the sweep reads all of it at every step; keep it well below the
# USB log window at 0x13800000).
SIZE_MB ?= 8
# Size of rom:/soakdata.bin for pisoak.z64 (it must end below 0x13800000)
SOAK_MB ?= 48

all: pitiming.z64 pisoak.z64
N64_CFLAGS += -O2 -DPI_FILE_MB=$(SIZE_MB) -DSOAK_MB=$(SOAK_MB) $(EXTRA_CFLAGS)

filesystem/pidata.bin: mkdata.ts Makefile
	@mkdir -p filesystem
	bun mkdata.ts $(SIZE_MB) $@

fssoak/soakdata.bin: mkdata.ts pidata.h Makefile
	@mkdir -p fssoak
	bun mkdata.ts --soak $(SOAK_MB) $@

$(BUILD_DIR)/pitiming.dfs: filesystem/pidata.bin
$(BUILD_DIR)/pitiming.elf: $(BUILD_DIR)/main.o
$(BUILD_DIR)/main.o: pidata.h
pitiming.z64: N64_ROM_TITLE = "n64-llm pitiming"
pitiming.z64: $(BUILD_DIR)/pitiming.dfs

$(BUILD_DIR)/pisoak.dfs: N64_MKDFS_ROOT = fssoak
$(BUILD_DIR)/pisoak.dfs: fssoak/soakdata.bin
$(BUILD_DIR)/pisoak.elf: $(BUILD_DIR)/soak.o
$(BUILD_DIR)/soak.o: pidata.h
pisoak.z64: N64_ROM_TITLE = "n64-llm pisoak"
pisoak.z64: $(BUILD_DIR)/pisoak.dfs

clean:
	rm -rf $(BUILD_DIR) filesystem fssoak *.z64

-include $(wildcard $(BUILD_DIR)/*.d)
.PHONY: all clean
