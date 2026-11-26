/** 手工搜索的 ak1 协议，对应 Rust canonical。对象键按 Unicode 码点排序，数组保留原序。 */
const encoder = new TextEncoder();
function compareKeys(a: string, b: string): number {
  for (let i = 0; i < a.length && i < b.length; i++) {
    const x = a.codePointAt(i)!,
      y = b.codePointAt(i)!;
    if (x !== y) return x - y;
    if (x > 65535) i++;
  }
  return a.length - b.length;
}

function digest(value: unknown) {
  let lo = 0x84222325,
    hi = 0xcbf29ce4;
  const buffer = new DataView(new ArrayBuffer(8));
  const byte = (b: number) => {
    const x = (lo ^ b) >>> 0,
      product = x * 435;
    hi = (Math.imul(hi, 435) + (x << 8) + Math.floor(product / 4294967296)) >>> 0;
    lo = product >>> 0;
  };
  const size = (tag: number, n: number) => {
    byte(tag);
    for (let i = 0; i < 8; i++) {
      byte(n % 256);
      n = Math.floor(n / 256);
    }
  };
  const string = (s: string) => {
    if (/^[\x00-\x7f]*$/.test(s)) {
      size(3, s.length);
      for (let i = 0; i < s.length; i++) byte(s.charCodeAt(i));
    } else {
      const bytes = encoder.encode(s);
      size(3, bytes.length);
      for (const b of bytes) byte(b);
    }
  };
  const write = (v: unknown) => {
    if (v == null || (typeof v === 'number' && !Number.isFinite(v))) byte(0);
    else if (typeof v === 'boolean') {
      byte(1);
      byte(+v);
    } else if (typeof v === 'number') {
      byte(2);
      buffer.setFloat64(0, v === 0 ? 0 : v, true);
      for (let i = 0; i < 8; i++) byte(buffer.getUint8(i));
    } else if (typeof v === 'string') string(v);
    else if (Array.isArray(v)) {
      size(4, v.length);
      for (const item of v) write(item);
    } else {
      const obj = v as Record<string, unknown>;
      const keys = Object.keys(obj)
        .filter((k) => obj[k] !== undefined)
        .sort(compareKeys);
      size(5, keys.length);
      for (const k of keys) {
        string(k);
        write(obj[k]);
      }
    }
  };
  write(value);
  return { lo, hi };
}
export function structuredKey(value: unknown): string {
  const { hi, lo } = digest(value);
  return 'ak1-' + hi.toString(16).padStart(8, '0') + lo.toString(16).padStart(8, '0');
}
export const structuredSeed = (value: unknown): number => digest(value).lo;
