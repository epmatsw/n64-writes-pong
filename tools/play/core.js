// core.js: the entry point of docs/play/n64js-core.js (built by tools/play-build.ts).
// It wires up the n64js emulator core without n64js's own page, debugger or WebGL renderer: the
// generated Pong draws every pixel with the CPU, so a frame is simply the 16-bit framebuffer that
// the Video Interface points at, copied to a 2D canvas. The wiring follows n64js's
// src/headless/headless_env.js. This file is part of this repository (public domain); the code it
// imports is n64js (MIT).
import { simulateBoot } from './src/boot.js';
import { ControllerInputs } from './src/controllers.js';
import { fixRomByteOrder } from './src/endian.js';
import { Hardware } from './src/hardware.js';
import { Joybus } from './src/joybus.js';
import { initCPU } from './src/cpu/r4300.js';
import { generateCICType, uint8ArrayReadString } from './src/romdb.js';
import { initRSP } from './src/rsp/rsp.js';
import { OS_TV_NTSC, countryNorthAmerica, tvTypeFromCountry } from './src/system_constants.js';

// N64 controller button bits, as the joybus reports them.
export const BUTTON = { A: 0x8000, B: 0x4000, Z: 0x2000, START: 0x1000, UP: 0x0800, DOWN: 0x0400, LEFT: 0x0200, RIGHT: 0x0100 };
export const WIDTH = 320, HEIGHT = 240;

// n64js prints its boot chatter with console.log; keep the page's console quiet.
function quietly(fn) {
  const log = console.log;
  console.log = () => {};
  try { return fn(); } finally { console.log = log; }
}

// boot(rom) starts the ROM (an ArrayBuffer; it is copied) and returns the running machine:
//   runFrame()        emulate up to the next vertical blank; false once the machine has stopped
//   setButtons(mask)  controller 1, a mask of BUTTON bits
//   draw(rgba)        copy the displayed framebuffer into a WIDTH*HEIGHT*4 byte array; false if
//                     the video output is not up yet
//   error()           the reason it stopped, or null
export function boot(rom) {
  const n64js = window.n64js;
  const romBuffer = rom.slice(0);
  fixRomByteOrder(romBuffer);
  const bytes = new Uint8Array(romBuffer);
  const country = bytes[62];
  const rominfo = {
    id: 'pong',
    name: uint8ArrayReadString(bytes, 32, 20),
    cic: quietly(() => generateCICType(bytes)),
    country: country || countryNorthAmerica,
    tvType: country ? tvTypeFromCountry(country) : OS_TV_NTSC,
    save: 'Eeprom4k',
  };

  let cpu0 = null;
  let fatal = null;
  const hardware = new Hardware(rominfo, { headless: true });
  const inputs = Array.from({ length: 4 }, () => new ControllerInputs());
  const joybus = new Joybus(hardware, inputs);

  n64js.hardware = () => hardware;
  n64js.joybus = () => joybus;
  n64js.getLocalStorageItem = () => undefined;
  n64js.setLocalStorageItem = () => {};
  n64js.ui = () => ({ displayError() {}, displayWarning() {} });
  n64js.check = () => {};
  n64js.warn = () => {};
  n64js.stopForBreakpoint = () => cpu0?.breakExecution();
  n64js.halt = (message) => { fatal = String(message); cpu0?.breakExecution(); };
  n64js.returnControlToSystem = () => cpu0?.breakExecution();
  n64js.onPresent = () => {};
  n64js.breakpoints = () => ({ isBreakpoint: () => false, toggle() {} });

  quietly(() => {
    hardware.createROM(romBuffer);
    hardware.reset();
    initCPU(hardware);
    initRSP(hardware);
    hardware.loadROM();
    simulateBoot(hardware.cpu0, hardware, rominfo);
  });
  cpu0 = hardware.cpu0;

  const ram = hardware.cachedMemDevice.mem.u8;
  const vi = hardware.viRegDevice;

  return {
    setButtons(mask) { inputs[0].buttons = mask & 0xffff; },
    error() { return fatal; },
    runFrame() {
      if (fatal) return false;
      const target = hardware.verticalBlankCount + 1;
      // The VI hands control back at every vertical blank. Before the ROM has set the VI up there
      // are none, so the loop is bounded.
      try {
        quietly(() => {
          for (let i = 0; i < 3 && hardware.verticalBlankCount < target && !fatal; i++) cpu0.run(3_000_000);
        });
      } catch (e) {
        fatal = String(e && e.message || e);
      }
      return !fatal;
    },
    draw(rgba) {
      const origin = vi.dramAddrReg & 0x00fffffe;
      const pitch = vi.hWidthReg & 0xfff;
      if (!origin || pitch < WIDTH || !vi.is16BitMode || origin + pitch * HEIGHT * 2 > ram.length) return false;
      let o = 0;
      for (let y = 0; y < HEIGHT; y++) {
        let p = origin + y * pitch * 2;
        for (let x = 0; x < WIDTH; x++, p += 2, o += 4) {
          const hi = ram[p], lo = ram[p + 1];  // big-endian RGBA 5551
          const r = hi >> 3, g = ((hi & 7) << 2) | (lo >> 6), b = (lo >> 1) & 31;
          rgba[o] = (r << 3) | (r >> 2);
          rgba[o + 1] = (g << 3) | (g >> 2);
          rgba[o + 2] = (b << 3) | (b >> 2);
          rgba[o + 3] = 255;
        }
      }
      return true;
    },
  };
}
