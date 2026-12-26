import encoded from '../../artifacts/wasm/kernel';
import type { GamePosition } from './types';
import type { RandomSource } from './core/random';

export class RuleError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'RuleError';
  }
}
interface Port extends WebAssembly.Exports {
  memory: WebAssembly.Memory;
  input(size: number): number;
  request(): number;
  output(): number;
}
const encoder=new TextEncoder(), decoder=new TextDecoder();
let module:WebAssembly.Module | undefined, port:Port|undefined;
let source: RandomSource|undefined;
let failed: {error:unknown}|undefined;
export function kernelModule() {
  return module ??= new WebAssembly.Module(Uint8Array.from(atob(encoded),c=>c.charCodeAt(0)));
}
export function attachKernel(value:WebAssembly.Module) {
  if(module && module!==value) throw new Error('不能替换运行中的规则实例');
  module=value;
}
function createPort(){
  const host={
    clock:()=>performance.now(),
    draw(ptr:number,len:number){
      try{
        const value=source!(Array.from(new Float64Array(port!.memory.buffer,ptr,len)));
        if(!(value>=0 && value<1))throw new Error('Random source must return a value in [0, 1).');
        return value;
      }catch(error){failed={error};return NaN;}
    },
  };
  return new WebAssembly.Instance(kernelModule(),{host}).exports as Port;
}
function request<T>(op:string,id:number,args:unknown,to?:number,roll?:RandomSource):T{
  if(source)throw new Error('随机回调不能重入规则引擎');
  const api=port??=createPort();
  const bytes=encoder.encode(JSON.stringify({op,id,args,to}));
  const start=api.input(bytes.length);
  new Uint8Array(api.memory.buffer,start,bytes.length).set(bytes);
  source=roll;
  try{
    const n=api.request();
    if(failed)throw failed.error;
    const result=JSON.parse(decoder.decode(new Uint8Array(api.memory.buffer,api.output(),n)));
    if('Err' in result)throw new RuleError(result.Err);
    return result.Ok;
  }finally{source=undefined;failed=undefined;}
}
// 槽按实例循环回收。旧快照、外部编辑和跨线程副本按需重导，不能命中重用后的身份。
interface Binding {id:number; text:string}
const bindings=new WeakMap<GamePosition,Binding>(), slots:Binding[]=[];
let cursor=0;
function reserve(){const id=cursor;cursor=(cursor+1)%128;return id;}
function bind(s:GamePosition,id:number,text=JSON.stringify(s)){
  const entry={id,text};
  bindings.set(s,entry);slots[id]=entry;
  return id;
}
function handle(s:GamePosition){
  const old=bindings.get(s),text=JSON.stringify(s);
  if(old && slots[old.id]===old && old.text===text)return old.id;
  const id=reserve();
  request('load',0,s,id);
  return bind(s,id,text);
}
export function query<T>(s:GamePosition,op:string,...args:unknown[]):T {
  return request(op,handle(s),args);
}
export function call<T>(op:string,...args:unknown[]):T {
  return request(op,0,args);
}
export function commit<T extends GamePosition>(s:GamePosition|null,op:string,args:unknown[],roll?:RandomSource):T{
  const id=s?handle(s):0,to=reserve();
  const result=request<T>(op,id,args,to,roll);
  bind(result,to);
  return result;
}
