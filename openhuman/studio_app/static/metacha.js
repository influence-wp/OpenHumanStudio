import * as view from './metacha-view.js';
const $ = id=>document.getElementById(id);
const labels = {
  anny:'人体 · ANny', smal:'四足动物 · SMAL', mean:'平均形态', female:'女性',male:'男性',athletic:'健壮',full:'丰满',slender:'纤细',
  big_cats:'大型猫科',dogs:'犬科',horses:'马',cows:'牛',hippos:'河马',
  Global:'整体比例',Torso:'躯干',Arms:'手臂',Legs:'腿部','Neck & Hands':'颈部与手掌',
  Trunk:'躯干',Forelegs:'前肢',Hindlegs:'后肢','Head & tail':'头颈与尾部',
  Height:'身高',Fat:'体脂', 'Masculine/Feminine':'性别特征',Muscularity:'肌肉量',Waist:'腰围','High Hip':'高臀围',Hip:'臀围',
  Inseam:'内侧腿长',Rise:'裆高',Chest:'胸围',Underbust:'下胸围','Across Shoulder':'肩宽','Shoulder Height':'肩高',
  'Neck to Waist':'颈腰长','Upper Arm Length':'上臂长',Bicep:'上臂围','Lower Arm Length':'前臂长',Forearm:'前臂围',Wrist:'腕围',
  Thigh:'大腿围',Knee:'膝围',Calf:'小腿围','Neck Base':'颈根围',Neck:'颈围','Neck Length':'颈长','Hand Circumference':'手围',
  'Withers Height':'肩隆高','Trunk Length':'躯干长','Chest Girth':'胸围','Belly Girth':'腹围','Croup Girth':'臀围',
  'Fore Upper Length':'前肢上段长','Shoulder Width':'肩宽','Fore Lower Length':'前臂长','Fore Lower Girth':'前臂围',
  'Fore Pastern Length':'前掌骨段长','Fore Pastern Girth':'前掌骨段围','Front Paw Width':'前掌宽',
  'Hind Upper Length':'后肢上段长','Hip Width':'髋宽','Hind Lower Length':'后肢小腿长','Hind Lower Girth':'后肢小腿围',
  'Hind Pastern Length':'跖骨段长','Hind Pastern Girth':'跖骨段围','Hind Paw Width':'后掌宽','Neck Girth':'颈围','Head Width':'头宽','Tail Length':'尾长',
  head:'头部',neck:'颈部',shoulders:'肩带',chest:'胸部',abdomen_waist:'腰腹',pelvis_glutes:'骨盆与臀部',upperarm:'上臂',forearm:'前臂',
  thigh:'大腿',calf:'小腿',hand:'手掌',foot:'足部',back:'背部',pelvis:'骨盆',abdomen:'腹部',tail:'尾部',fore_upper:'前肢上段',
  fore_lower:'前肢下段',fore_pastern:'前肢掌骨',front_paw:'前掌',hind_upper:'后肢上段',hind_lower:'后肢下段',hind_pastern:'后肢跖骨',hind_paw:'后掌',
  forehead:'额部',brow:'眉弓',eye:'眼眶',nose_bridge:'鼻梁',nose_tip:'鼻尖',cheek:'脸颊',ear:'耳朵',mouth_upper:'上唇',mouth_lower:'下唇',muzzle:'口鼻部',jaw_chin:'下颌与颏',cranium:'颅顶',
  measure:'测量约束',body:'身体分区',face:'面部分区',scale:'局部缩放',x:'左右位置',y:'上下位置',z:'前后位置',
};
const name=k=>labels[k]||k;
function regionLabel(k){
  const side=k.match(/_([lr])$/);
  return (side&&!$('mirror').checked?(side[1]==='l'?'左':'右'):'')+name(k.replace(/_[lr]$/,''));
}
let id,data,tab='measure',region,active,packet,preset='mean',accepted={},values={},history=[],busy=false,pending=null,version=0,reframe=false,fields=new Map();
let revision,generation,reading=false,loading=0,recovery='';
const limits=()=>data.limits[preset];
const spec=k=>data.measures.find(m=>m.name===k.slice(8));
const center=k=>k.startsWith('measure/')?data.defaults[preset][k.slice(8)]:0;
const last=k=>k.startsWith('measure/')?packet.meta.measures[k.slice(8)]:(values[k]??0);
const keyRegion=k=>k.startsWith('measure/')?k.slice(8):k.split('/')[1];
const measure=k=>k.startsWith('measure/');
function ranges(k){
  let [lo,hi]=limits()[k];
  if(measure(k) && spec(k).kind!=='semantic' && spec(k).name!==data.size && data.size) {
    const ratio=(values['measure/'+data.size]??data.defaults[preset][data.size])/data.defaults[preset][data.size];
    lo*=ratio;hi*=ratio;
  }
  return [Math.min(lo,last(k)),Math.max(hi,last(k))];
}
function button(title,run,on=false){
  const b=document.createElement('button');b.textContent=title;b.classList.toggle('on',on);b.onclick=run;return b;
}
function snapshot(){return {preset,values:{...accepted},mirror:$('mirror').checked}}
function remember(){
  const x=snapshot();
  if(JSON.stringify(history.at(-1))!==JSON.stringify(x))history.push(x);
  if(history.length>60)history.shift();
  $('undo').disabled=false;
}
async function request(path,body){
  const r=await fetch('/api/metacha'+path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{});
  if(!r.ok)throw Object.assign(Error((await r.json()).detail||'服务未响应'),{status:r.status});
  if(r.headers.get('content-type')?.includes('application/json'))return r.json();
  const buffer=await r.arrayBuffer(), [bytes,n,j]=new Uint32Array(buffer,0,3);
  const meta=JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,12,bytes)));
  const offset=12+4*Math.ceil(bytes/4);
  return {meta,vertices:new Float32Array(buffer,offset,n),joints:new Float32Array(buffer,offset+n*4,j)};
}
function submit(fit=false){
  reframe ||= fit;
  pending={id,version:++version,preset,values:{...values},symmetric:$('mirror').checked};
  $('status').textContent='正在求解';$('export').disabled=true;
  if(!busy)drain();
}
function display(res,next){
  packet=res;accepted={...next};values={...accepted};
  $('loader').hidden=true;$('note').textContent='';
  view.update(packet);
  if(reframe)view.frame(tab==='face'?'head':'body');
  reframe=false;
  const q=packet.meta.quality;
  $('qstate').textContent='通过';
  $('quality').textContent='翻面 '+q.reversed+'　穿插 '+q.crossings+'　最大残差 '+q.max_error_mm.toFixed(2)+' mm';
  $('meshInfo').textContent=(packet.vertices.length/3).toLocaleString()+' 顶点　'+data.parents.length+' 关节　'+data.body.length+' 身体区　'+data.face.length+' 面部区';
  $('status').textContent='已就绪';
  $('status').dataset.revision=revision;
  if(!fields.size)rebuild();
  sync();
}
async function drain(){
  busy=true;
  while(pending){
    const req=pending;pending=null;
    try{
      const res=await request('/'+req.id+'/edit?revision='+revision,{preset:req.preset,values:req.values,symmetric:req.symmetric});
      // An intermediate drag sample can already be committed even when another is queued.
      revision=res.meta.revision;
      recovery='';
      if(req.version!==version)continue;
      display(res,req.values);
    }catch(error){
      if(error.status===409){
        pending=null;recovery='其他编辑已生效，未覆盖该版本。';
        $('status').textContent='编辑已更新，正在同步';
        break;
      }
      if(req.version!==version)continue;
      recovery=error.message+'，已保留上次有效结果。';
      values={...accepted};$('note').textContent=recovery;
      $('status').textContent='已回退';
      if(!packet){$('loader').textContent=error.message;continue}
      sync();
    }
  }
  busy=false;$('export').disabled=!packet;
  if(recovery)refresh();
}
function install(next,info){
  if(id!==next){tab='measure';region=null;active=null}
  id=next;packet=null;history=[];accepted={};values={};preset='mean';
  $('undo').disabled=true;$('mirror').checked=true;
  fields.clear();data=info;view.install(data);
}
async function load(next){
  const serial=++version;
  loading=serial;pending=null;
  $('loader').textContent='正在载入模型…';$('loader').hidden=false;
  try{
    const info=await request('/'+next);
    if(serial!==version)return;
    install(next,info);submit(true);
  }finally{if(loading===serial)loading=0}
}
function interacting(){
  return busy||loading||pending||document.querySelector('.param input:active,.param input[type=number]:focus');
}
async function refresh(){
  if(reading||interacting()||document.hidden)return;
  const serial=version;
  reading=true;
  try{
    const state=await request('/live?since='+(recovery?'':revision||''));
    if((state.revision===revision&&!recovery)||serial!==version||interacting())return;
    const changed=state.profile!==id,replace=changed||generation!==state.generation;
    const [info,res]=await Promise.all([
      replace?request('/'+state.profile):null,
      request('/live/mesh?revision='+state.revision),
    ]);
    if(serial!==version||interacting())return;
    $('profile').replaceChildren(...state.profiles.map(p=>new Option(name(p.id),p.id)));
    $('profile').value=state.profile;
    reframe=changed||preset!==state.preset;
    if(replace)install(state.profile,info);
    else if(packet&&!recovery)remember();
    revision=state.revision;generation=state.generation;
    preset=state.preset;$('mirror').checked=state.symmetric;
    fields.clear();display(res,state.values);$('export').disabled=false;
    $('note').textContent=recovery;recovery='';
  }catch(error){
    if(error.status!==409&&!packet)failed(error);
  }finally{reading=false}
}
function usePreset(p){
  remember();preset=p;values={};accepted={};active=null;fields.clear();
  submit(true);
}
function groupList(){
  if(tab==='measure')return [...new Set(data.measures.map(m=>m.group))];
  return data[tab].filter(r=>!$('mirror').checked||!r.peer||!r.name.endsWith('_r')).map(r=>r.name);
}
function groupKeys(r){
  const link=$('mirror').checked;
  if(tab==='measure')return data.measures.filter(m=>m.group===r).map(m=>'measure/'+m.name);
  const paired=data[tab].find(z=>z.name===r)?.peer;
  return Object.keys(limits()).filter(k=>!measure(k)&&keyRegion(k)===r&&(k.startsWith('face/')===(tab==='face'))&&(!link||paired||!k.endsWith('/x')));
}
function navigate(mode,next){
  if(!packet)return;
  const changed=(tab==='face')!==(mode==='face');
  tab=mode;region=next;active=null;rebuild();sync();
  if(changed)view.frame(mode==='face'?'head':'body');
}
function rebuild(){
  const groups=groupList();
  if(!groups.includes(region))region=groups[0];
  $('identityCount').textContent=Object.keys(data.limits).length+' 种';
  $('presets').replaceChildren(...Object.keys(data.limits).map(p=>button(name(p),()=>usePreset(p),preset===p)));
  document.querySelectorAll('[data-tab]').forEach(b=>b.classList.toggle('on',b.dataset.tab===tab));
  $('sectionLabel').textContent=name(tab);
  $('regions').replaceChildren(...groups.map(r=>{
    const b=button(regionLabel(r),()=>navigate(tab,r),region===r);
    b.dataset.region=r;
    const count=document.createElement('small');count.textContent=groupKeys(r).length;
    b.append(count);return b;
  }));
  $('kind').textContent=name(tab)+'　/　'+name(preset);
  $('title').textContent=regionLabel(region);
  $('parameters').replaceChildren();$('parameters').scrollTop=0;
  const keys=groupKeys(region);
  active=keys.includes(active)?active:keys[0];
  fields.clear();
  let section;
  for(const key of keys){
    const [kind,,mode]=key.split('/');
    const group=kind==='shape'?'体表形态':kind==='joint'?'骨骼比例':kind==='face'?(isNaN(mode)?'位置与大小':'局部形态'):'';
    if(section!==group&&group){
      const h=document.createElement('h2');h.textContent=section=group;$('parameters').append(h);
    }
    addField(key);
  }
}
function addField(key){
  const [kind,part,mode]=key.split('/'),m=measure(key),semantic=m&&spec(key).kind==='semantic';
  const title=m?name(keyRegion(key)):isNaN(mode)?name(mode):'模式 '+(Number(mode)+1);
  const [unit,factor,dec]=m?(semantic?['%',100,1]:['cm',100,1]):mode==='scale'?['%',100,1]:isNaN(mode)?['mm',1000,1]:['σ',1,2];
  const row=document.createElement('div');
  row.className='param';row.dataset.control=key;
  row.innerHTML='<div class="field"><label></label><input type="number"><small></small><button type="button" title="清除这个调节">↺</button></div><div class="slider"><input type="range" step="any"></div>';
  const [box,slider]=row.querySelectorAll('input'),label=row.querySelector('label');
  label.textContent=title;label.title=m?keyRegion(key):regionLabel(part)+' · '+title;
  box.step=10**(-dec);box.setAttribute('aria-label',title+'数值');slider.setAttribute('aria-label',title);
  row.querySelector('small').textContent=unit;
  const focus=()=>{active=key;highlight()};
  label.onclick=focus;label.ondblclick=()=>clear(key);
  row.querySelector('button').onclick=()=>clear(key);
  function change(v){values[key]=v;active=key;box.value=(v*factor).toFixed(dec);fill(key,v);highlight();submit()}
  slider.onpointerdown=()=>{remember();focus()};
  slider.onkeydown=ev=>{if(!ev.repeat)remember()};
  slider.oninput=()=>change(slider.valueAsNumber);
  box.onfocus=()=>{focus();box.select()};
  box.onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();box.blur();if(!(key in values))box.onchange()}};
  box.onchange=()=>{
    if(!Number.isFinite(box.valueAsNumber)){sync();return}
    remember();const [a,b]=ranges(key);change(Math.max(a,Math.min(b,box.valueAsNumber/factor)));
  };
  $('parameters').append(row);fields.set(key,{row,slider,box,unit,factor,dec,title});
}
function clear(key){
  remember();delete values[key];active=key;submit();
}
function fill(key,v){
  const {slider,box,factor,dec,unit}=fields.get(key);
  const [lo,hi]=ranges(key),zero=center(key);
  slider.min=lo;slider.max=hi;slider.value=v;box.min=lo*factor;box.max=hi*factor;
  slider.title=(lo*factor).toFixed(dec)+' – '+(hi*factor).toFixed(dec)+' '+unit;
  const percent=x=>Math.min(100,Math.max(0,(x-lo)/Math.max(hi-lo,1e-9)*100))+'%';
  const style=slider.parentNode.style;
  style.setProperty('--zero',percent(zero));style.setProperty('--low',percent(Math.min(zero,v)));style.setProperty('--high',percent(Math.max(zero,v)));
}
function highlight(){
  fields.forEach(({row},key)=>row.classList.toggle('active',key===active));
  const item=fields.get(active),v=item?(last(active)*item.factor).toFixed(item.dec):'';
  view.inspect(tab,tab==='measure'?keyRegion(active):region,item?item.title+'  '+v+' '+item.unit:'');
}
function sync(){
  fields.forEach(({row,box,factor,dec},key)=>{
    const v=last(key);fill(key,v);
    if(document.activeElement!==box)box.value=(v*factor).toFixed(dec);
    row.classList.toggle('changed',key in values);
  });
  document.querySelectorAll('[data-region]').forEach(b=>b.classList.toggle('edited',groupKeys(b.dataset.region).some(k=>k in values)));
  $('selection').textContent=name(id)+'　/　'+name(preset)+'　/　已编辑 '+Object.keys(values).length+' 项';
  highlight();
}
$('profile').onchange=()=>load($('profile').value).catch(error=>{recovery=error.message;refresh()});
$('undo').onclick=()=>{
  if(!history.length)return;
  const item=history.pop();
  $('mirror').checked=item.mirror;values=item.values;preset=item.preset;
  $('undo').disabled=!history.length;
  fields.clear();submit(true);
};
$('reset').onclick=()=>usePreset(preset);
$('export').onclick=()=>view.saveOBJ('metacha-'+id+'-'+preset);
$('mirror').onchange=()=>{
  if(!packet)return;
  const old=snapshot();old.mirror=!old.mirror;history.push(old);$('undo').disabled=false;
  const linked=$('mirror').checked;
  for(const [key,v] of Object.entries(values)){
    if(measure(key))continue;
    const [kind,r,mode]=key.split('/');
    const other=data[kind==='face'?'face':'body'].find(t=>t.name===r)?.peer;
    if(!other){if(linked&&mode==='x')delete values[key];continue}
    const peer=kind+'/'+other+'/'+mode;
    if(linked) {
      if(r.endsWith('_r')){
        if(!(peer in values))values[peer]=mode==='x'?-v:v;
        delete values[key];
      }
    }else if(peer in limits())values[peer]=mode==='x'?-v:v;
  }
  fields.clear();submit();
};
document.querySelectorAll('[data-tab]').forEach(b=>b.onclick=()=>navigate(b.dataset.tab,null));
view.onPick((mode,r)=>navigate(mode,$('mirror').checked?r.replace(/_r$/,'_l'):r));
function failed(e){$('loader').hidden=false;$('loader').textContent=e.message;$('status').textContent='载入失败'}
await refresh();
setInterval(refresh,1000);
document.addEventListener('visibilitychange',refresh);
