import {View, layers, tint, angles} from './calibration-view.js';

const $=id=>document.getElementById(id);
function status(msg,error=false) {
  $('message').textContent=msg;
  $('message').style.color=error?'#ff9c87':'';
}
async function request(path,command) {
  const res=await fetch('/api/calibration/'+path,command ? {
    method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(command)
  }:{cache:'no-store'});
  if(!res.ok) throw Error((await res.json().catch(()=>null))?.detail || res.statusText);
  return res.json();
}
function button(parent,label,fn) {
  const el=document.createElement('button');
  el.textContent=label;
  el.onclick=fn;
  parent.append(el);
  return el;
}
function swatch(color) {
  const i=document.createElement('i');
  i.style.background=color;
  return i;
}
function dialog(title,text,initial=null,notice=false){
  const el=document.querySelector('dialog');
  $('dlgTitle').textContent=title;
  $('dlgText').textContent=text;
  $('cancel').hidden=notice;
  $('entry').hidden=initial===null;
  $('entry').value=initial||'';
  $('ok').textContent=notice?'知道了':'确认';
  el.returnValue='cancel';
  el.showModal();
  if(initial!==null) $('entry').select();
  else $('ok').focus();
  return new Promise(resolve=>{
    el.onclose=()=>resolve(el.returnValue==='ok' ? (initial===null ? true : $('entry').value.trim()) : null);
  });
}

let target,reference,state,selected,tool='orbit',busy=false,stroke=[],drawing=false;
const visible=new Set(['core']);
const overlay=$('overlay'),ctx=overlay.getContext('2d');
const tools={
  orbit:['旋转','M12 2v20M2 12h20M5 9l-3 3 3 3m14-6 3 3-3 3M9 5l3-3 3 3M9 19l3 3 3-3','拖动旋转 · 右键平移 · 滚轮缩放'],
  brush:['笔刷','M8 15 19 3q3-2 2 2L11 18M8 15c-6-1-3 4-6 6 7 1 11-1 6-6Z','左键涂抹 · 右键旋转 · 滚轮缩放'],
  erase:['擦除','M11 20H7L2 15 14 3l7 7-10 10Zm-5-9 7 7m-3 2h12','擦除当前分区 · 右键旋转'],
  polygon:['套索','M3 6l12-3 6 11-9 7-9-6ZM3 5v2m12-5v2m6 9v2M12 20v2','按住左键圈选，松开闭合 · Esc 取消'],
  smooth:['平滑','M2 6q5-4 10 0t10 0M2 12q5-4 10 0t10 0M2 18q5-4 10 0t10 0','拖动局部平滑 · 右键旋转'],
  landmark:['标记','M12 22S4 14 4 9a8 8 0 1116 0q0 5-8 13ZM9 9a3 3 0 106 0 3 3 0 10-6 0','点击表面添加解剖标记，顶点编号可用于贴表锚点']
};

function repaint(){
  for(const view of [target,reference]) view.style(selected,$('display').value,visible);
}
function markerList(){
  const layer=$('markerLayer').value, menu=$('landmarks'), prev=menu.value;
  const items=Object.entries(state.landmarks).filter(([k])=>
    layer?k.startsWith(layer+'.'):!k.startsWith('detail.')&&!k.startsWith('handle.'));
  menu.replaceChildren(new Option('全部 · '+items.length,''),...items.map(([k,v])=>new Option(k+' · '+v,k)));
  if(items.some(([k])=>k===prev))menu.value=prev;
  target.markerLayer=layer;
  target.marker=menu.value;
}
function list(){
  $('regions').replaceChildren();
  $('count').textContent=state.regions.length;
  for(const r of target.regions) {
    if(!r.name.toLowerCase().includes($('search').value.toLowerCase())) continue;
    const el=button($('regions'),'',()=>{
      selected=r.name;
      $('display').value='weight';
      list();repaint();
    });
    const label=document.createElement('span'),size=document.createElement('small');
    label.textContent=r.name;size.textContent=r.ids.length;
    el.append(swatch('#'+tint(r.name).getHexString()),label,size);
    el.classList.toggle('active',r.name===selected);
    el.title=r.name;
  }
  $('selected').textContent=selected||'请先创建区域';
  for(const id of ['mirror','smoothAll','remove','rename']) $(id).disabled=!selected;
}
function jointFields(){
  const j=state.joints[$('joint').selectedIndex];
  $('role').value=j?.role||'core';
  $('anchor').value=j?.anchor??'';
  $('owner').value=j?.owner||selected||'';
  $('setJoint').disabled=!j || $('joint').selectedIndex===0;
  $('role').onchange();
}
function apply(data){
  state=data;
  target.update(state);
  if(data.vertices){
    $('tag').textContent='目标  /  '+data.name;
    $('stats').textContent=target.mesh.geometry.attributes.position.count.toLocaleString()+' 顶点 · '+state.joints.length+' 关节';
  }
  $('asset').value=data.asset;
  $('dirty').textContent=state.saved?'已载入 · 独立副本':'● 未保存';
  $('rev').textContent='R'+state.revision;
  $('undo').disabled=!data.undo;
  $('redo').disabled=!data.redo;
  if(!state.regions.some(r=>r.name===selected)) selected=state.regions[0]?.name;
  const prev=$('joint').value;
  $('joint').replaceChildren(...state.joints.map(j=>new Option(j.name,j.name)));
  if(state.joints.some(j=>j.name===prev)) $('joint').value=prev;
  $('owner').replaceChildren(...state.regions.map(r=>new Option(r.name,r.name)));
  markerList();
  jointFields();list();repaint();
}
async function catalog(){
  const c=await request('assets');
  const prev=$('reference').value;
  const options=()=>c.assets.map(id=>{
    const option=new Option(id==='industrial_v2/calibration/archetype'?'metacha · 标定原型':
      id.startsWith('calibration/versions/')?id.split('/').pop():id,id);
    option.title=id;
    return option;
  });
  $('asset').replaceChildren(...options());
  $('reference').replaceChildren(new Option('不显示参考',''),...(c.template?[new Option('MetaHuman','@metahuman')]:[]),...options());
  $('reference').value=prev;
}
async function run(op,params={}) {
  if(busy||!state) return;
  busy=true;
  status('处理中…');
  try{
    const data=await request('command',{revision:state.revision,op,region:selected,...params});
    if(op==='validate'){
      const g=data.report;
      status('已完成原型几何检查');
      await dialog('原型检查','未覆盖顶点 '+g.uncovered+' · 退化面 '+g.degenerate_faces.length+
        '\n非相邻三角形穿插 '+g.crossings.length+' 对\n分区连通块超过 1 的区域 '+
        (Object.keys(g.regions).filter(k=>g.regions[k].components>1).join('、')||'无')+
        '\n\n此处只检查当前原型，训练前还需复核数据集。',null,true);
      return;
    }
    if(op==='save') await catalog();
    if(['create','rename'].includes(op)) {
      selected=params.name;$('search').value='';$('display').value='weight';
    }
    if(op==='open') {$('search').value='';target.preset('front')}
    if(op==='landmark') {
      visible.add('mark');
      $('layers').lastChild.classList.add('active');
    }
    apply(data);
    status(op==='save'?'已保存至 outputs/'+data.asset : op==='landmark'?
      '已标记 '+params.name+' · 顶点 '+data.landmarks[params.name]:'已更新 · '+data.asset);
  }catch(e){status(e.message,true);$('asset').value=state.asset}
  finally{busy=false}
}
function setTool(key){
  tool=key;
  stroke=[];drawing=false;clear();
  for(const el of $('tools').children) el.classList.toggle('active',el.dataset.key===key);
  $('guide').textContent=tools[key][2];
  target.controls.mouseButtons.LEFT=key==='orbit'?0:null;
  target.controls.mouseButtons.RIGHT=key==='orbit'?2:0;
  target.canvas.style.cursor=key==='orbit'?'grab':'crosshair';
  if(!['orbit','landmark'].includes(key)) {$('display').value='weight';repaint()}
}
function clear(){ctx.clearRect(0,0,overlay.width,overlay.height)}
function point(e){
  const box=target.canvas.getBoundingClientRect();
  return [e.clientX-box.left,e.clientY-box.top];
}
function trace(p){
  clear();
  ctx.lineCap='round';ctx.lineJoin='round';
  ctx.strokeStyle=tool==='erase'?'#ff927b':'#71ffdf';
  const radius=Number($('radius').value);
  if(stroke.length){
    ctx.beginPath();ctx.moveTo(...stroke[0]);
    for(const pt of stroke)ctx.lineTo(...pt);
    ctx.lineWidth=tool==='polygon'?2:radius*2;
    ctx.globalAlpha=tool==='polygon'?1:.35;
    ctx.stroke();ctx.globalAlpha=1;
    if(tool==='polygon'){ctx.fillStyle='#5affcd38';ctx.fill()}
  }
  ctx.lineWidth=1.5;
  ctx.beginPath();ctx.arc(...p,['landmark','polygon'].includes(tool)?4:radius,0,Math.PI*2);ctx.stroke();
}
function bindPaint(){
  const el=target.canvas;
  new ResizeObserver(()=>{overlay.width=el.clientWidth;overlay.height=el.clientHeight}).observe(el);
  el.addEventListener('pointerdown',e=>{
    if(tool==='orbit'||busy||e.button!==0||!state) return;
    e.stopImmediatePropagation();
    el.setPointerCapture(e.pointerId);
    drawing=true;stroke=[point(e)];trace(stroke[0]);
  },true);
  el.addEventListener('pointermove',e=>{
    if(tool==='orbit')return;
    if(drawing)stroke.push(point(e));
    trace(point(e));
  });
  el.addEventListener('pointerleave',()=>{if(!drawing)clear()});
  el.addEventListener('pointercancel',()=>{drawing=false;stroke=[];clear()});
  el.addEventListener('pointerup',async e=>{
    if(!drawing||e.button!==0)return;
    drawing=false;
    const cam=target.projection();
    const params={points:stroke.map(cam.point),view:cam.view,
      radius:Math.max(1,Math.round($('radius').value*cam.scale)),strength:$('strength').value/100};
    stroke=[];clear();
    if(tool==='landmark'){
      const layer=$('markerLayer').value;
      const key=layer?layer+'.'+selected+(layer==='detail'?'.':''):'';
      params.name=await dialog('标定表面点','同名标记将移动到新位置。精细点格式为 detail.区域.名称。',$('landmarks').value||key);
      if(!params.name)return;
    }
    await run(tool,params);
  });
}
async function init(){
  target=new View($('target')); reference=new View($('compare'));
  target.peer=reference;reference.peer=target;
  $('markerLayer').onchange=$('landmarks').onchange=()=>{
    visible.add('mark');$('layers').lastChild.classList.add('active');markerList();repaint();
  };
  for(const [key,[name,path]] of Object.entries(tools)){
    const b=button($('tools'),name,()=>setTool(key));
    b.dataset.key=key;
    b.insertAdjacentHTML('afterbegin','<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="'+path+'"/></svg>');
  }
  const names=['正','背','左','右','顶','底','斜','仰'];
  Object.keys(angles).forEach((key,i)=>button($('angles'),names[i],()=>target.preset(key)));
  for(const [role,label] of Object.entries({core:'核心',dependent:'依赖',surface:'贴表',mark:'标记'})){
    const b=button($('layers'),label,()=>{
      if(visible.has(role))visible.delete(role);else visible.add(role);
      b.classList.toggle('active',visible.has(role));repaint();
    });
    b.prepend(swatch(layers[role]||'#fff'));b.classList.toggle('active',visible.has(role));
  }
  $('reference').onchange=async()=>{
    const id=$('reference').value;
    $('compare').hidden=!id;
    $('refTag').textContent='正在载入参考…';
    if(!id)return;
    try{
      const data=await request('reference?asset='+encodeURIComponent(id));
      if($('reference').value!==id)return;
      reference.update(data);reference.sync(target);$('refTag').textContent='参考  /  '+data.name;repaint();
    }catch(e){status(e.message,true);$('compare').hidden=true}
  };
  $('asset').onchange=async()=>{
    if(!state.saved && !await dialog('切换原型','未保存的编辑会丢失，是否继续？')){
      $('asset').value=state.asset;return;
    }
    run('open',{asset:$('asset').value,discard:true});
  };
  $('joint').onchange=jointFields;
  $('role').onchange=()=>{
    $('anchor').hidden=$('role').value!=='surface';
    $('owner').hidden=$('role').value!=='core';
  };
  $('setJoint').onclick=()=>run('joint',{joint:$('joint').value,role:$('role').value,
    anchor:$('anchor').value,owner:$('owner').value});
  $('undo').onclick=()=>run('undo');$('redo').onclick=()=>run('redo');
  $('save').onclick=()=>run('save');$('verify').onclick=()=>run('validate');
  $('smoothAll').onclick=()=>run('smooth',{strength:$('strength').value/100});
  $('mirror').onclick=async()=>{
    const peer=state.regions.find(r=>r.name===selected)?.peer;
    const dest=await dialog('镜像分区','将 '+selected+' 的权重沿 X 轴镜像到目标区域。',peer||'');
    if(dest)run('mirror',{target:dest});
  };
  $('search').oninput=list;$('display').onchange=repaint;
  for(const k of ['create','rename'])$(k).onclick=async()=>{
    const name=await dialog(k==='rename'?'重命名分区':'创建分区','分区名称',k==='rename'?selected:'');
    if(name)run(k,{name});
  };
  $('remove').onclick=async()=>{
    if(await dialog('删除区域','删除 '+selected+'？可通过撤销恢复。'))run('delete');
  };
  $('radius').oninput=()=>$('sizeValue').value=$('radius').value+' px';
  $('strength').oninput=()=>$('powerValue').value=$('strength').value+'%';
  $('radius').oninput();$('strength').oninput();
  document.addEventListener('keydown',e=>{
    if(document.querySelector('dialog').open||e.target.matches('input,select'))return;
    if(e.key==='Escape')setTool('orbit');
    if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='z'){e.preventDefault();run(e.shiftKey?'redo':'undo')}
  });
  bindPaint();setTool('orbit');
  await catalog();apply(await request('state'));status('就绪 · '+state.asset);
  window.addEventListener('beforeunload',e=>{
    if(state&&!state.saved){e.preventDefault();e.returnValue=''}
  });
  setInterval(async()=>{
    if(busy||drawing||document.hidden||document.querySelector('dialog').open)return;
    try{
      const d=await request('state?since='+state.revision);
      if(!busy&&!drawing&&d.vertices&&d.revision!==state.revision){
        if(d.asset!==state.asset)await catalog();
        apply(d);status('已同步共享编辑');
      }
    }catch(e){status(e.message,true)}
  },1500);
}
init().catch(e=>status(e.message,true));
