const ready = wasm_bindgen({module_or_path:Uint8Array.from(atob('__BINARY__'), c=>c.charCodeAt(0))});
self.onmessage = async ({data:{rgba, w, h, cut, effort, contours, id}})=>{
  let out;
  try {
    await ready;
    out = wasm_bindgen.compare(rgba, w, h, cut, effort, contours);
    const before = out.before(), after = out.after(), bytes = out.payload();
    self.postMessage({id, before, after, bytes, changes:out.changes}, [before.buffer,after.buffer,bytes.buffer]);
  } catch(e) { self.postMessage({id,error:String(e)}); }
  finally { if (out) out.free(); }
};
