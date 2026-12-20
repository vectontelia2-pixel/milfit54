const base=self.registration.scope, key='milfit54:'+base+':4.2',aiKey='milfit54-ai:'+base+':1';
const url=x=>new URL(x,base).href;
const shell=['vision42.js','index.html','manifest.webmanifest','milfit-logo.svg','milfit-logo-512.png'].map(url);
const ai=['vision.js','ort.wasm.min.js','ort-wasm-simd-threaded.mjs','ort-wasm-simd-threaded.wasm',...Array.from({length:5},(_,i)=>'swin-0'+i)].map(url);
self.oninstall=e=>e.waitUntil((async()=>{const cache=await caches.open(key);await cache.addAll(shell.map(x=>new Request(x,{cache:'reload'})));await self.skipWaiting()})());
self.onactivate=e=>e.waitUntil((async()=>{for(const k of await caches.keys())if(k.startsWith('milfit54:'+base+':')&&k!==key)await caches.delete(k);await self.clients.claim()})());
self.onfetch=e=>{
 const r=e.request;if(r.method!=='GET'||!r.url.startsWith(base))return;
 const u=r.url.split('?')[0], model=ai.includes(u);
 if(!model&&!shell.includes(u)&&u!==base)return;
 e.respondWith((async()=>{
 const c=await caches.open(model?aiKey:key);
 const hit=await c.match(u===base?shell[0]:u);
 return hit||fetch(r);
 })())
};
