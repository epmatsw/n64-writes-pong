// Build a raw SD card image (sparse file) holding host files, for bin/gopher64-llm --sd-image.
// usage: bun tools/sd-image.ts out.img PART_LBA [--cluster SECTORS] local:/card/path ...
// An MBR with one FAT32 (or --exfat) partition starting at sector PART_LBA (past 4 GiB by default in the
// Makefiles, so sector numbers need more than 32 bits of bytes), made with hdiutil and
// newfs_msdos (no root). The files are copied onto the fresh volume, so they are contiguous;
// a real card may fragment them, which the ROM handles (src/llm/sc64sd.h keeps extents).
import { $ } from "bun";
import { closeSync, openSync, writeSync } from "node:fs";

const args = Bun.argv.slice(2);
const ci = args.indexOf("--cluster");
const cluster = ci >= 0 ? Number(args.splice(ci, 2)[1]) : 8; // 4 KB clusters
const xi = args.indexOf("--exfat"), exfat = xi >= 0; if (exfat) args.splice(xi, 1);
const fi = args.indexOf("--fragment"); // --fragment N: leave N 1 MB holes in front of the files, so they are fragmented
const holes = fi >= 0 ? Number(args.splice(fi, 2)[1]) : 0;
const [out, lbaS, ...files] = args;
if (!out || !lbaS || !files.length) { console.error("usage: bun tools/sd-image.ts out.img PART_LBA [--cluster SECTORS] [--exfat] [--fragment N] local:/card/path ..."); process.exit(1); }
const partLBA = Number(lbaS);
const pairs = files.map(f => { const i = f.indexOf(":/"); if (i < 0) throw new Error("want local:/card/path, got " + f); return [f.slice(0, i), f.slice(i + 1)]; });
let bytes = 0;
for (const [l] of pairs) bytes += Bun.file(l).size;
// FAT32 needs at least 65525 clusters; leave room for the FATs and slack
const minBytes = exfat ? 0 : 70000 * cluster * 512;
const partSectors = Math.ceil(Math.max(bytes * 1.1 + (64 << 20) + holes * (2 << 20), minBytes) / 512 / 2048) * 2048;
const total = (partLBA + partSectors) * 512;

await $`rm -f ${out} && mkfile -n ${total} ${out}`;
const mbr = new Uint8Array(512), dv = new DataView(mbr.buffer), pe = 446;
mbr[pe + 4] = exfat ? 0x07 : 0x0c; // exFAT / FAT32 LBA
mbr.fill(0xfe, pe + 1, pe + 4); mbr.fill(0xfe, pe + 5, pe + 8);
dv.setUint32(pe + 8, partLBA, true);
dv.setUint32(pe + 12, partSectors, true);
mbr[510] = 0x55; mbr[511] = 0xaa;
const fd = openSync(out, "r+");
writeSync(fd, mbr, 0, 512, 0); // in place: Bun.write would truncate the sparse file
closeSync(fd);

const att = await $`hdiutil attach -imagekey diskimage-class=CRawDiskImage -nomount ${out}`.text();
const disk = att.split("\n")[0].split(/\s+/)[0];
const part = att.split("\n").map(l => l.split(/\s+/)[0]).find(d => /s1$/.test(d)) ?? disk + "s1";
try {
  const raw = part.replace("/dev/disk", "/dev/rdisk");
  if (exfat) await $`newfs_exfat -b ${cluster * 512} -v N64LLM ${raw}`.quiet();
  else await $`newfs_msdos -F 32 -c ${cluster} -v N64LLM ${raw}`.quiet();
  await $`hdiutil detach ${disk}`.quiet();
  const mnt = (await $`hdiutil attach -imagekey diskimage-class=CRawDiskImage ${out}`.text())
    .split("\n").map(l => l.split("\t").pop()!.trim()).find(p => p.startsWith("/Volumes/"));
  if (!mnt) throw new Error("image did not mount");
  if (holes) { // 2*holes 1 MB files, then every other one deleted: free space in 1 MB pieces
    const mb = new Uint8Array(1 << 20);
    for (let i = 0; i < 2 * holes; i++) await Bun.write(`${mnt}/fill${i}.bin`, mb);
    await $`sync`;
    for (let i = 0; i < 2 * holes; i += 2) await $`rm ${mnt}/fill${i}.bin`;
    await $`sync`;
  }
  for (const [l, c] of pairs) {
    await $`mkdir -p ${mnt + c.slice(0, c.lastIndexOf("/"))}`;
    await $`cp ${l} ${mnt + c}`;
  }
  await $`hdiutil detach ${mnt}`.quiet();
} catch (e) {
  await $`hdiutil detach -force ${disk}`.nothrow().quiet();
  throw e;
}
console.log(`wrote ${out}: ${(total / 2 ** 30).toFixed(2)} GiB raw (sparse), ${exfat ? "exFAT" : "FAT32"} at LBA ${partLBA}, ${cluster * 512}-byte clusters${holes ? `, ${holes} holes before the files` : ""}: ${pairs.map(p => p[1]).join(", ")}`);
