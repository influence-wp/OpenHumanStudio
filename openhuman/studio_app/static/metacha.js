import {setPoints} from './metacha-points.js';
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
  elbow:'肘部',wrist:'手腕',knee:'膝部',groin:'腹股沟',gluteus:'臀部',
  thigh:'大腿',calf:'小腿',hand:'手掌',foot:'足部',back:'背部',pelvis:'骨盆',abdomen:'腹部',tail:'尾部',fore_upper:'前肢上段',
  fore_lower:'前肢下段',fore_pastern:'前肢掌骨',front_paw:'前掌',hind_upper:'后肢上段',hind_lower:'后肢下段',hind_pastern:'后肢跖骨',hind_paw:'后掌',
  forehead:'额部',brow:'眉弓',eye:'眼眶',nose_bridge:'鼻梁',nose_tip:'鼻尖',cheek:'脸颊',ear:'耳朵',mouth_upper:'上唇',mouth_lower:'下唇',muzzle:'口鼻部',jaw_chin:'下颌与颏',cranium:'颅顶',
  center:'中心',side:'侧缘',temple:'太阳穴',crown:'颅顶',parietal:'顶侧',occipital:'枕部',inner:'内侧',outer:'外侧',arch:'眉峰',
  upper:'上睑',lower:'下缘',root:'鼻根',ridge:'鼻脊',tip:'鼻尖',ala:'鼻翼',nostril:'鼻孔',base:'鼻底',zygomatic:'颧弓',
  apple:'颊峰',hollow:'颊下',helix:'耳尖',rim:'耳轮',lobe:'耳垂',tragus:'耳屏',philtrum:'人中',cupid:'唇峰',edge:'唇缘',
  corner:'嘴角',fold:'颏唇沟',chin:'颏前点',menton:'颏下点',angle:'下颌角',pad:'吻垫',
  sculpt:'比例与雕塑',proportions:'身体比例',contour:'躯干轮廓',bust:'胸部微调',seat:'臀部微调',
  look:'妆造材质',skin:'基础材质',hair:'发型与发色',cheeks:'面颊',shadow:'眼妆',lips:'唇妆',coat:'被毛与斑纹',brows:'眉妆',
  eyes:'眼睛材质',teeth:'牙齿',crown:'牙冠与牙列',bite:'牙弓与咬合',enamel:'牙釉质与牙龈',
  alignment:'骨架位置',limbs:'四肢轮廓',head_width:'头宽',neck_width:'颈部宽度',upperarm_width:'上臂宽度',forearm_width:'前臂宽度',
  thigh_width:'大腿宽度',thigh_depth:'大腿厚度',knee_width:'膝部宽度',calf_width:'小腿宽度',shin_depth:'小腿厚度',
  ankle_width:'脚踝宽度',foot_width:'脚掌宽度',foot_length:'脚掌长度',shoulder_height:'肩部高度',pelvis_height:'骨盆高度',knee_height:'膝部高度',
  head_forward:'头部前后',rib_forward:'胸廓前后',waist_forward:'腰部前后',hip_forward:'髋部前后',knee_forward:'膝部前后',ankle_forward:'脚踝前后',
  head_scale:'头部大小',neck_length:'颈长',shoulder_width:'肩宽',torso_length:'躯干长度',arm_length:'臂长',leg_length:'腿长',
  hand_scale:'手掌大小',foot_scale:'脚掌大小',rib_span:'胸廓宽度',rib_depth:'胸廓厚度',waist_span:'腰部宽度',waist_depth:'腰部厚度',
  hip_span:'髋部宽度',hip_depth:'髋部厚度',breast_size:'胸部大小',breast_lift:'胸部高度',breast_separation:'胸距',
  breast_fullness:'胸部饱满度',glute_fullness:'臀部饱满度',glute_lift:'臀部高度',pitch:'俯仰',yaw:'偏转',roll:'倾斜',
  measure:'测量约束',body:'身体分区',face:'面部分区',scale:'局部缩放',x:'左右位置',y:'上下位置',z:'前后位置',
};
const name=k=>labels[k]||k;
function regionLabel(k){
  const side=k.match(/_([lr])$/);
  return (side&&!$('mirror').checked?(side[1]==='l'?'左':'右'):'')+name(k.replace(/_[lr]$/,''));
}
let id,data,tab='measure',region,active,packet,preset='mean',accepted={},values={},history=[],busy=false,pending=null,version=0,reframe=false,fields=new Map();
let revision,generation,reading=false,loading=0,recovery='';
let look={},acceptedLook={},eyeSide='both';
const visual=()=>!!data?.appearance?.[tab];
const cameraFor=mode=>mode==='eyes'||mode==='teeth'?mode:mode==='face'||mode==='look'?'head':'body';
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
function snapshot(){return {preset,values:{...accepted},appearance:{...acceptedLook},mirror:$('mirror').checked}}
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
let gesture=null, layer='face', markerName=null, unlockedCenter=null;
const detail=k=>k.startsWith('landmark/');
const allPoints=()=>data.markers||[];
const flipAxis=k=>/\/(x|yaw|roll)$/.test(k);
const peerName=k=>{
  const [kind,r,mode]=k.split('/');
  if(measure(k))return null;
  if(kind==='sculpt')return /_[lr]$/.test(k)?k.slice(0,-1)+(k.endsWith('_l')?'r':'l'):null;
  const other=detail(k)?allPoints().find(p=>p.kind==='landmark'&&p.name===r)?.peer:
    data[kind==='face'?'face':'body'].find(t=>t.name===r)?.peer;
  const peer=kind+'/'+other+'/'+mode;
  return other&&other!==r&&peer in limits()?peer:null;
};
const centerPrefix=()=>layer+'/'+(layer==='landmark'?markerName:region)+'/';
const centerOffsets=prefix=>['x','yaw','roll'].map(axis=>prefix+axis);
const canOffset=prefix=>!$('mirror').checked&&
  (unlockedCenter===prefix||centerOffsets(prefix).some(k=>values[k]));
function canonical(k){
  const peer=peerName(k),r=k.split('/')[1];
  const secondary=k.startsWith('sculpt/')?k.endsWith('_r'):detail(k)?allPoints().find(p=>p.kind==='landmark'&&p.name===r)?.secondary:r?.endsWith('_r');
  return $('mirror').checked&&secondary&&peer?peer:k;
}
function restorePose(){
  values={...accepted};
  view.update(packet);
  $('export').disabled=false;$('status').textContent='已就绪';
  $('qstate').classList.remove('pending');$('qstate').textContent='通过';
  sync();
}
function begin(keys,point=null){
  if(gesture||!packet||busy||loading||!keys.length)return false;
  const base=keys.map(k=>values[k]??last(k));
  const job=gesture={keys,base,point,changed:false,frame:0,revision,ready:false,
    vertices:new Float32Array(packet.vertices.length),joints:new Float32Array(packet.joints.length)};
  $('export').disabled=true;
  job.pending=request('/'+id+'/directions?revision='+revision,{keys}).then(d=>{
    if(gesture!==job||job.revision!==revision)return;
    job.direction=d;job.ready=true;
    if(job.delta)movePoint(job.delta);
    else if(job.changed)schedule();
  }).catch(error=>{
    if(gesture!==job)return;
    if(error.status===409||job.point){
      end(true);recovery=error.message;refresh();
    }
  });
  return true;
}
function markPreview(){
  if(!gesture.changed){
    remember();gesture.changed=true;
    $('status').textContent='本地预览';
    $('note').textContent='';
    $('qstate').textContent='松开后校验';$('qstate').classList.add('pending');
  }
  schedule();
}
function schedule(){
  if(!gesture.ready||gesture.frame)return;
  const job=gesture;
  job.frame=requestAnimationFrame(()=>{
    job.frame=0;
    if(gesture!==job||revision!==job.revision)return;
    const delta=job.keys.map((k,i)=>(values[k]??job.base[i])-job.base[i]);
    for(const attr of ['vertices','joints']){
      const out=job[attr],basis=job.direction[attr];
      out.set(packet[attr]);
      for(let i=0;i<delta.length;i++){
        if(!delta[i])continue;
        const start=i*out.length;
        for(let j=0;j<out.length;j++)out[j]+=delta[i]*basis[start+j];
      }
    }
    if(tab==='measure')fields.forEach(({box,slider,factor,dec},k)=>{
      if(job.keys.includes(k))return;
      const n=k.slice(8);
      const cur=packet.meta.measures[n]+delta.reduce((sum,x,i)=>sum+x*job.direction.meta.measures[i][n],0);
      box.value=(cur*factor).toFixed(dec);slider.value=cur;
    });
    const item=fields.get(active);
    view.preview(job,item?item.title+'  '+item.box.value+' '+item.unit:'');
  });
}
async function end(cancel=false){
  const job=gesture;
  if(!job||job.ending&&!cancel)return;
  job.ending=true;
  if(!cancel&&job.delta&&!job.ready)await job.pending;
  if(gesture!==job)return;
  gesture=null;cancelAnimationFrame(job.frame);
  if(cancel||!job.changed){restorePose();return}
  for(const k of job.keys)if(!measure(k)&&values[k]===0&&!(k in accepted))delete values[k];
  submit(false,true);
}
function showChange(k,v){
  values[k]=v;
  const item=fields.get(k);
  if(!item)return;
  item.box.value=(v*item.factor).toFixed(item.dec);
  item.row.classList.add('changed');fill(k,v);
}
function movePoint(delta){
  const job=gesture;
  if(!job?.point)return;
  job.delta=delta;
  if(!job.ready)return;
  const i=job.point.vertex*3;
  let max=0;
  job.keys.forEach((k,col)=>{
    const axis='xyz'.indexOf(k.at(-1));
    const gain=job.direction.vertices[col*packet.vertices.length+i+axis];
    if(Math.abs(gain)<1e-5)return;
    const [lo,hi]=ranges(k);
    const amount=delta[axis]/gain;
    const v=Math.abs(amount)<1e-8?job.base[col]:Math.min(hi,Math.max(lo,job.base[col]+amount));
    if(Math.abs(v-job.base[col])>max){max=Math.abs(v-job.base[col]);active=k}
    showChange(k,v);
  });
  if(max>1e-8||job.changed)markPreview();
}
function pointLabel(p){
  const part=p.name.split('.')[1];
  const eye={inner:'内眼角',outer:'外眼角',upper:'上眼睑',lower:'下眼睑'};
  const label=p.region.startsWith('eye_')&&eye[part]||regionLabel(part||'');
  return part?regionLabel(p.region)+' · '+label:regionLabel(p.region);
}
function pickPoint(p){
  const name=$('mirror').checked&&p.secondary&&p.peer?p.peer:p.name;
  const group=name.split('.')[0];
  markerName=p.kind==='landmark'?name:null;
  navigate('face',group);
  return 'xyz'.split('').map(axis=>p.kind+'/'+name+'/'+axis).filter(k=>fields.has(k));
}
const pointEvents={
  select:pickPoint,
  begin:p=>!busy&&!gesture&&begin(pickPoint(p),p),
  move:movePoint,end,title:pointLabel
};
function updatePoints(){
  const toggle=$('showPoints'),show=toggle.getAttribute('aria-pressed')==='true';
  toggle.hidden=tab!=='face'||!allPoints().length;
  toggle.title=show?'隐藏控制点，保留当前选择和形状':'显示当前编辑模式的控制点';
  const items=!toggle.hidden&&show?allPoints().filter(p=>p.kind===layer):[];
  const selected=layer==='landmark'?markerName:region;
  setPoints(items,p=>p.name===selected||($('mirror').checked&&p.peer===selected),pointEvents);
  $('tips').textContent=items.length?'拖点塑形 · Shift 微调 · Alt 调深度 · 空白处旋转':'拖动旋转 · 滚轮缩放 · 右键平移';
}
function submit(frame=false,fit=false){
  reframe ||= frame;
  pending={id,fit,version:++version,preset,values:{...values},symmetric:$('mirror').checked,appearance:{...look}};
  $('status').textContent='正在求解';$('export').disabled=true;
  if(!busy)drain();
}
function display(res,next,appearance){
  packet=res;accepted={...next};values={...accepted};
  acceptedLook={...appearance};look={...acceptedLook};
  $('loader').hidden=true;
  $('note').textContent=res.meta.limit?res.meta.limit+'，已保留可行值。':'';
  $('qstate').classList.remove('pending');
  view.update(packet,look);
  if(reframe)view.frame(cameraFor(tab));
  reframe=false;
  const q=packet.meta.quality;
  $('qstate').textContent='通过';
  $('quality').textContent='翻面 '+q.reversed+'　穿插 '+q.crossings+'　测量残差 '+q.max_error_mm.toFixed(2)+' mm';
  $('quality').title=q.outside_mm==null?'':'关节越界 '+q.outside_mm.toFixed(3)+' mm，骨段反向 '+q.inverted_bones+' 个';
  const d=data.dimensions;
  $('meshInfo').textContent=(packet.vertices.length/3).toLocaleString()+' 顶点　'+data.parents.length+' 关节　'+
    data.body.length+' 身体区'+(d?' · '+d.body_raw+' 维':'')+'　'+data.face.length+' 面部区'+(d?' · '+d.face_pca+' 维':'');
  $('meshInfo').title=d?'身体 Raw = '+d.body_joint+' 骨骼 + '+d.body_shape+' 体表。'+d.body_global+' 个全局系数映射到这些方向。面部仅统计 PCA，测量、手柄和精细点另计。':'';
  $('status').textContent='已就绪';
  $('status').dataset.revision=revision;
  if(!fields.size){
    const scroll=$('parameters').scrollTop;
    rebuild();
    if(visual())$('parameters').scrollTop=scroll;
  }
  sync();
}
async function drain(){
  busy=true;
  while(pending){
    const req=pending;pending=null;
    try{
      const res=await request('/'+req.id+'/edit?revision='+revision+(req.fit?'&fit=true':''),{preset:req.preset,values:req.values,symmetric:req.symmetric,appearance:data.appearance?req.appearance:undefined});
      revision=res.meta.revision;
      recovery='';
      if(req.version!==version)continue;
      display(res,res.meta.applied||req.values,req.appearance);
    }catch(error){
      if(error.status===409){
        pending=null;recovery='其他编辑已生效，未覆盖该版本。';
        $('status').textContent='编辑已更新，正在同步';
        break;
      }
      if(req.version!==version)continue;
      recovery=error.message+'，已保留上次有效结果。';
      values={...accepted};look={...acceptedLook};$('note').textContent=recovery;
      $('status').textContent='已回退';
      if(!packet){$('loader').textContent=error.message;continue}
      restorePose();
    }
  }
  busy=false;$('export').disabled=!packet;
  if(recovery)refresh();
}
function install(next,info){
  if(id!==next){tab='measure';region=null;active=null}
  layer='face';markerName=null;unlockedCenter=null;setPoints([],()=>false,pointEvents);
  id=next;packet=null;history=[];accepted={};values={};preset='mean';
  look={};acceptedLook={};eyeSide='both';
  $('archGap').value=info.kind==='humanoid'?4:14;
  if(['eyes','teeth','look'].includes(tab)&&!info.appearance?.[tab])tab='measure';
  $('undo').disabled=true;$('mirror').checked=true;
  fields.clear();data=info;view.install(data);
  if(tab==='sculpt'&&!Object.keys(limits()).some(k=>k.startsWith('sculpt/')))tab='measure';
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
  return playing||busy||loading||pending||gesture||document.querySelector('.param input:active,.param input[type=number]:focus');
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
    if(state.symmetric)for(const k of Object.keys(state.values)){
      const left=canonical(k);
      if(left!==k){state.values[left]=state.values[k]*(flipAxis(k)?-1:1);delete state.values[k]}
    }
    fields.clear();display(res,state.values,state.appearance);$('export').disabled=false;
    $('note').textContent=recovery;recovery='';
  }catch(error){
    if(error.status!==409&&!packet)failed(error);
  }finally{reading=false}
}
function usePreset(p){
  remember();preset=p;values={};accepted={};look={};acceptedLook={};active=null;unlockedCenter=null;fields.clear();
  submit(true);
}
const areaFor=mode=>['face','eyes','teeth'].includes(mode)?'face':mode==='look'?'look':'body';
function groupList(){
  if(visual())return Object.keys(data.appearance[tab]);
  if(tab==='measure')return [...new Set(data.measures.map(m=>m.group))];
  if(tab==='sculpt')return [...new Set(Object.keys(limits()).filter(k=>k.startsWith('sculpt/')).map(keyRegion))];
  return data[tab].filter(r=>!$('mirror').checked||!r.peer||!r.name.endsWith('_r')).map(r=>r.name);
}
function pointOptions(r){
  return allPoints().filter(p=>p.kind==='landmark'&&p.region===r&&(!$('mirror').checked||!p.secondary));
}
function groupKeys(r){
  if(visual())return Object.keys(data.appearance[tab][r]).map(field=>r+'/'+field);
  if(tab==='measure')return data.measures.filter(m=>m.group===r).map(m=>'measure/'+m.name);
  if(tab==='face'&&layer==='landmark'){
    return pointOptions(r).flatMap(p=>'xyz'.split('').filter(axis=>axis!=='x'||p.peer||canOffset('landmark/'+p.name+'/'))
      .map(axis=>'landmark/'+p.name+'/'+axis));
  }
  if(tab==='sculpt')return Object.keys(limits()).filter(k=>k.startsWith('sculpt/'+r+'/')&&canonical(k)===k);
  const keys=Object.keys(limits()).filter(k=>keyRegion(k)===r&&
    (tab==='face'?k.startsWith('face/'):k.startsWith('joint/')||k.startsWith('shape/'))&&
    (!flipAxis(k)||peerName(k)||canOffset('face/'+r+'/')));
  const order=k=>{
    const [kind,,axis]=k.split('/');
    if(kind==='joint')return Number(axis);
    if(kind==='shape')return 1000+Number(axis);
    return isNaN(axis)?['x','y','z','scale','pitch','yaw','roll'].indexOf(axis):7+Number(axis);
  };
  keys.sort((a,b)=>order(a)-order(b));
  return keys;
}
function currentKeys(){
  return tab==='eyes'&&eyeSide==='both'?[...groupKeys('eye_l'),...groupKeys('eye_r')]:groupKeys(region);
}
function navigate(mode,next){
  if(!packet)return;
  const changed=cameraFor(tab)!==cameraFor(mode);
  tab=mode;region=next;active=null;
  if(visual()&&$('weights').classList.contains('on'))$('weights').classList.remove('on');
  rebuild();sync();
  if(changed)view.frame(cameraFor(mode),visual()?'front':undefined);
}
function rebuild(){
  const groups=groupList();
  if(!groups.includes(region))region=tab==='eyes'&&eyeSide==='eye_r'?'eye_r':groups[0];
  $('presets').replaceChildren(...Object.keys(data.limits).map(p=>new Option(name(p),p)));
  $('presets').value=preset;
  const area=areaFor(tab);
  document.querySelectorAll('[data-area]').forEach(b=>{
    b.hidden=b.dataset.area==='look'&&!data.appearance?.look;
    b.classList.toggle('on',b.dataset.area===area);
  });
  document.querySelectorAll('[data-tab]').forEach(b=>{
    const mode=b.dataset.tab;
    b.hidden=areaFor(mode)!==area||(mode==='sculpt'&&!Object.keys(limits()).some(k=>k.startsWith('sculpt/')))||
      (['eyes','teeth'].includes(mode)&&!data.appearance?.[mode]);
    b.classList.toggle('on',mode===tab);
  });
  $('subtabs').hidden=$('subtabs').querySelectorAll('button:not([hidden])').length<2;
  $('sectionLabel').textContent=name(tab);
  $('regions').replaceChildren(...groups.map(r=>new Option(regionLabel(r),r)));
  $('regions').value=region;
  $('parameters').replaceChildren();$('parameters').scrollTop=0;
  let keys=groupKeys(region);
  $('measureTools').hidden=tab!=='measure';
  $('regions').hidden=tab==='eyes';
  $('mirror').parentNode.hidden=visual();
  $('eyeTools').hidden=tab!=='eyes';
  $('teethTools').hidden=tab!=='teeth';
  $('expression').hidden=area!=='face'||!data.hasExpressions;
  document.querySelectorAll('[data-eye]').forEach(b=>b.classList.toggle('on',b.dataset.eye===eyeSide));
  $('faceTools').hidden=tab!=='face'||!allPoints().length;
  const menu=$('pointChoice');
  menu.hidden=tab!=='face'||layer!=='landmark';
  if(!menu.hidden){
    const options=pointOptions(region);
    if(!options.some(p=>p.name===markerName))markerName=options[0]?.name;
    menu.replaceChildren(...options.map(p=>new Option(pointLabel(p),p.name)));
    menu.value=markerName||'';
    keys=keys.filter(k=>keyRegion(k)===markerName);
  }
  const prefix=centerPrefix(),off=canOffset(prefix);
  $('centerTools').hidden=tab!=='face'||!((prefix+'x') in limits())||!!peerName(prefix+'x');
  $('centerInfo').textContent=off?'可偏离中线':'中线已锁定';
  $('allowOffset').hidden=$('mirror').checked;
  $('allowOffset').textContent=off?'恢复中线':'允许偏离中线';
  document.querySelectorAll('[data-layer]').forEach(b=>{
    b.classList.toggle('on',b.dataset.layer===layer);
    b.disabled=!allPoints().some(p=>p.kind===b.dataset.layer);
  });
  updatePoints();
  active=keys.includes(active)?active:keys[0];
  fields.clear();
  if(visual()){
    for(const [key,spec] of Object.entries(data.appearance[tab][region]))addAppearance(key,spec);
    return;
  }
  let section;
  for(const key of keys){
    const [kind,,mode]=key.split('/');
    const group=kind==='sculpt'?'调节强度':kind==='landmark'?'精细位移':kind==='shape'?'体表形态':kind==='joint'?'骨骼比例':kind==='face'?(isNaN(mode)?'位置、旋转与大小':'局部形态'):'';
    if(section!==group&&group){
      const h=document.createElement('h2');h.textContent=section=group;
      if(!isNaN(mode)){
        const n=document.createElement('small');
        n.textContent=keys.filter(k=>k.startsWith(kind+'/')&&!isNaN(k.split('/')[2])).length+' 个模式';
        const energy=data.retained?.[kind]?.[region];
        if(energy!=null){
          n.textContent+=' · '+(energy*100).toFixed(1)+'% 能量';
          n.title='保留方向占本区标定自由度总方差的比例。单轴骨长只统计轴向变化。';
        }
        h.append(n);
      }
      $('parameters').append(h);
    }
    addField(key);
  }
}
function addAppearance(name,spec){
  const color=spec.unit==='color',key=region+'/'+name;
  const keys=tab==='eyes'&&eyeSide==='both'?['eye_l/'+name,'eye_r/'+name]:[key];
  const row=document.createElement('div');
  row.className='param lookRow';row.dataset.appearance=key;
  if(spec.unit==='choice'){
    const group=document.createElement('div');
    group.className='tabs';group.setAttribute('aria-label',spec.label);
    spec.options.forEach((name,i)=>{
      const button=document.createElement('button');
      button.textContent=name;button.classList.toggle('on',i===(look[key]??spec.default));
      button.onclick=()=>{
        remember();
        if(i===spec.default)delete look[key];else look[key]=i;
        view.applyLook(look);rebuild();submit();
      };
      group.append(button);
    });
    row.append(group);$('parameters').append(row);return;
  }
  row.innerHTML='<div class="field"><label></label><input><small></small><button type="button" title="恢复默认值">↺</button></div>';
  const label=row.querySelector('label'),box=row.querySelector('input'),unit=row.querySelector('small');
  label.textContent=spec.label;box.setAttribute('aria-label',spec.label);
  box.type=color?'color':'number';
  let slider,editing=false;
  function render(val){
    row.classList.toggle('changed',keys.some(k=>k in look));
    if(color){
      unit.textContent=val.toUpperCase();box.value=val;
      for(const b of row.querySelectorAll('.swatch'))b.classList.toggle('on',b.dataset.value===val);
    }else{
      box.value=Number((val*100).toFixed(1));slider.value=val;
      const pct=x=>(x-spec.min)/(spec.max-spec.min)*100+'%';
      const css=slider.parentNode.style;
      css.setProperty('--zero',pct(spec.default));css.setProperty('--low',pct(Math.min(spec.default,val)));
      css.setProperty('--high',pct(Math.max(spec.default,val)));
    }
  }
  function change(v,commit,reset=false){
    if(!editing){remember();editing=true}
    for(const k of keys){
      if(v===spec.default)delete look[k];else look[k]=v;
    }
    const opacity=region+'/opacity',strength=data.appearance[tab][region].opacity;
    if(color&&!reset&&strength&&!(look[opacity]??strength.default)){
      look[opacity]=.55;
      if(commit)rebuild();
    }
    render(v);view.applyLook(look);
    if(commit){editing=false;submit()}
    else{$('status').textContent='外观预览';$('export').disabled=true}
  }
  row.querySelector('button').onclick=()=>change(spec.default,true,true);
  if(color){
    row.classList.add('tint');
    box.oninput=()=>change(box.value,false);box.onchange=()=>change(box.value,true);
    const tray=document.createElement('div');tray.className='swatches';
    for(const value of spec.palette){
      const b=document.createElement('button');
      b.className='swatch';b.style.backgroundColor=value;b.dataset.value=value;b.title=value;
      b.setAttribute('aria-label',spec.label+' '+value);b.onclick=()=>change(value,true);
      tray.append(b);
    }
    row.append(tray);
  }else{
    unit.textContent='%';box.step=1;box.min=100*spec.min;box.max=100*spec.max;
    row.insertAdjacentHTML('beforeend','<div class="slider"><input type="range" step="0.01"></div>');
    slider=row.querySelector('input[type=range]');
    slider.min=spec.min;slider.max=spec.max;slider.setAttribute('aria-label',spec.label+'滑杆');
    slider.oninput=()=>change(slider.valueAsNumber,false);
    slider.onchange=()=>change(slider.valueAsNumber,true);
    box.onchange=()=>{
      if(Number.isFinite(box.valueAsNumber))change(Math.min(spec.max,Math.max(spec.min,box.valueAsNumber/100)),true);
      else render(look[key]??spec.default);
    };
    box.onkeydown=e=>{if(e.key==='Enter')box.blur()};
  }
  label.onclick=()=>box.focus();
  render(look[key]??spec.default);
  $('parameters').append(row);
}
function addField(key){
  const [kind,part,mode]=key.split('/'),m=measure(key),semantic=m&&spec(key).kind==='semantic';
  const paired=mode==='x'&&$('mirror').checked&&peerName(key);
  const title=m?name(keyRegion(key)):paired?'对称横移':kind==='sculpt'?regionLabel(mode):isNaN(mode)?name(mode):'模式 '+(Number(mode)+1);
  const [unit,factor,dec]=m?(semantic?['%',100,1]:['cm',100,1]):mode==='scale'||kind==='sculpt'?['%',100,1]:['pitch','yaw','roll'].includes(mode)?['°',1,1]:isNaN(mode)?['mm',1000,1]:['σ',1,2];
  const row=document.createElement('div');
  row.className='param';row.dataset.control=key;
  row.innerHTML='<div class="field"><label></label><input type="number"><small></small><button type="button" title="清除这个调节">↺</button></div><div class="slider"><input type="range" step="any"></div>';
  const [box,slider]=row.querySelectorAll('input'),label=row.querySelector('label');
  label.textContent=title;
  label.title=m?keyRegion(key):paired?'两侧同步调节间距，数值为每侧位移':'区域 '+regionLabel(part)+' · '+title;
  if(data.modeMm?.[key]!=null){
    const strength=document.createElement('span'),mm=data.modeMm[key];
    strength.className='strength';
    strength.textContent=(mm<.01?'<0.01':mm.toFixed(mm<1?2:1))+' mm';
    strength.title='平均形态下单侧调节 1σ 的估计最大位移';
    label.append(strength);
  }
  box.step=10**(-dec);box.setAttribute('aria-label',title+'数值');slider.setAttribute('aria-label',title);
  row.querySelector('small').textContent=unit;
  const focus=()=>{active=key;highlight()};
  label.onclick=focus;label.ondblclick=()=>clear(key);
  row.querySelector('button').onclick=()=>clear(key);
  if(!data.canPreview){
    // An already running server can serve newer static files before it is upgraded.
    slider.onpointerdown=()=>{remember();focus()};
    slider.onkeydown=e=>{if(!e.repeat)remember()};
    slider.oninput=()=>{active=key;showChange(key,slider.valueAsNumber);highlight();submit()};
  }else{
    let keyboard=false;
    slider.onpointerdown=e=>{
      if(!begin([key])){e.preventDefault();return}
      focus();
    };
    slider.onkeydown=e=>{
      if(e.key==='Escape'){keyboard=false;end(true);return}
      if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','PageUp','PageDown','Home','End'].includes(e.key))return;
      if(!keyboard){keyboard=begin([key]);focus()}
      if(!keyboard)e.preventDefault();
    };
    slider.oninput=()=>{
      if(!gesture&&!begin([key])){fill(key,last(key));return}
      if(!gesture.keys.includes(key))return;
      active=key;showChange(key,slider.valueAsNumber);markPreview();
    };
    slider.onchange=()=>{if(!keyboard&&gesture?.keys.includes(key))end()};
    slider.onpointerup=()=>{if(gesture?.keys.includes(key))end()};
    slider.onpointercancel=()=>end(true);
    slider.onkeyup=slider.onblur=()=>{if(keyboard){keyboard=false;end()}};
  }
  box.onfocus=()=>{focus();box.select()};
  box.onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();box.blur();if(!(key in values))box.onchange()}};
  box.onchange=()=>{
    if(!Number.isFinite(box.valueAsNumber)){sync();return}
    remember();const [a,b]=ranges(key);active=key;
    showChange(key,Math.max(a,Math.min(b,box.valueAsNumber/factor)));submit(false,true);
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
  for(const option of $('regions').options){
    const r=option.value,keys=groupKeys(r);
    const count=tab==='face'&&layer==='landmark'?pointOptions(r).length+' 点':keys.length+' 项';
    const edited=keys.some(k=>k in (visual()?look:values));
    option.textContent=regionLabel(r)+'　·　'+count+(edited?'　• 已调节':'');
  }
  $('clearGroup').disabled=!currentKeys().some(k=>k in (visual()?look:values));
  $('selection').textContent=name(id)+'　/　'+name(preset)+'　/　已编辑 '+(Object.keys(values).length+Object.keys(look).length)+' 项';
  highlight();
}
$('presets').onchange=()=>usePreset($('presets').value);
$('regions').onchange=()=>navigate(tab,$('regions').value);
$('profile').onchange=()=>load($('profile').value).catch(error=>{recovery=error.message;refresh()});
$('undo').onclick=()=>{
  if(!history.length)return;
  const item=history.pop();
  $('mirror').checked=item.mirror;values=item.values;look=item.appearance;preset=item.preset;
  $('undo').disabled=!history.length;
  fields.clear();submit(true);
};
$('reset').onclick=()=>usePreset(preset);
$('clearGroup').onclick=()=>{
  if(!packet||interacting())return;
  remember();
  const target=visual()?look:values;
  for(const k of currentKeys())delete target[k];
  submit();
};
$('pinGroup').onclick=()=>{
  if(!packet||interacting())return;
  remember();
  for(const k of groupKeys(region))values[k]=last(k);
  submit();
};
$('csv').onclick=()=>{
  if(!packet||interacting())return;
  const rows=[['测量项','名称','当前值','单位','锁定目标']];
  for(const m of data.measures){
    const k='measure/'+m.name,semantic=m.kind==='semantic';
    rows.push([name(m.name),m.name,(last(k)*100).toFixed(3),semantic?'%':'cm',k in accepted?(accepted[k]*100).toFixed(3):'']);
  }
  const csv=rows.map(row=>row.map(v=>'"'+v.replaceAll('"','""')+'"').join(',')).join('\r\n');
  const link=document.createElement('a');
  link.href=URL.createObjectURL(new Blob(['\ufeff',csv],{type:'text/csv;charset=utf-8'}));
  link.download='metacha-'+id+'-'+preset+'.csv';link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),1000);
};
$('calibrate').onclick=()=>{
  const panel=$('calibrationPanel'),frame=panel.querySelector('iframe');
  if(!frame.hasAttribute('src'))frame.src='/calibration';
  panel.showModal();
};
$('backToStudio').onclick=()=>$('calibrationPanel').close();
$('export').onclick=()=>view.saveOBJ('metacha-'+id+'-'+preset);
$('mirror').onchange=()=>{
  if(!packet)return;
  const old=snapshot();old.mirror=!old.mirror;history.push(old);$('undo').disabled=false;
  const linked=$('mirror').checked;
  unlockedCenter=null;
  for(const [key,v] of Object.entries(values)){
    if(measure(key))continue;
    const peer=peerName(key), flip=flipAxis(key);
    if(!peer){if(linked&&flip)delete values[key];continue}
    if(linked){
      if(canonical(key)!==key){
        if(!(peer in values))values[peer]=flip?-v:v;
        delete values[key];
      }
    }else if(!(peer in values))values[peer]=flip?-v:v;
  }
  fields.clear();submit();
};
$('allowOffset').onclick=()=>{
  const prefix=centerPrefix(),keys=centerOffsets(prefix).filter(k=>k in values);
  unlockedCenter=canOffset(prefix)?null:prefix;
  if(keys.length){
    remember();
    for(const k of keys)delete values[k];
    fields.clear();submit();
  }else navigate('face',region);
};
let playing=null;
const expression=$('expression');
function stopExpression(){
  if(!playing)return;
  cancelAnimationFrame(playing.frame);
  $('meshInfo').textContent=playing.info;
  playing=null;
  expression.textContent='▶ 表情测试';
  expression.setAttribute('aria-pressed','false');
  updatePoints();restorePose();
}
expression.onclick=async()=>{
  if(playing)return stopExpression();
  if(!packet||interacting())return;
  const job=playing={frame:0,info:$('meshInfo').textContent};
  expression.textContent='■ 停止测试';
  expression.setAttribute('aria-pressed','true');
  $('status').textContent='正在检查表情';
  $('facePoints').hidden=true;
  $('tips').textContent='临时预览 · 拖动旋转 · Esc 结束';
  try{
    const result=await request('/live/expression?revision='+revision+'&mesh=true',{probe:true});
    if(playing!==job)return;
    const {frames,fps,failed,joints,channels}=result.meta;
    const size=result.vertices.length/frames;
    $('meshInfo').textContent=(size/3).toLocaleString()+' 顶点（含口腔）　'+joints+' 关节　'+channels+' 个表情通道';
    $('status').textContent='表情预览 · '+frames+' 帧'+(failed?' · '+failed+' 帧需要复核':' · 未检出穿插');
    if(failed)$('note').textContent='本次预览有 '+failed+' 帧需要复核。';
    let start,last=-1;
    function show(time){
      start??=time;
      const k=Math.floor((time-start)*fps/1000);
      if(k>=frames)return stopExpression();
      if(k!==last)view.previewExpression(result.vertices.subarray(size*k,size*(k+1)));
      last=k;
      job.frame=requestAnimationFrame(show);
    }
    job.frame=requestAnimationFrame(show);
  }catch(error){
    if(playing!==job)return;
    stopExpression();$('note').textContent=error.message;
    if(error.status===409)refresh();
  }
};
document.addEventListener('pointerdown',e=>{
  if(e.target!==expression&&e.target!==$('canvas'))stopExpression();
},true);
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'||(e.target!==expression&&e.key!=='Tab'))stopExpression();
},true);
document.addEventListener('visibilitychange',()=>{if(document.hidden)stopExpression()});
$('showPoints').onclick=()=>{
  const toggle=$('showPoints');
  toggle.setAttribute('aria-pressed',toggle.classList.toggle('on'));
  updatePoints();view.positionPoints();
};
document.querySelectorAll('[data-eye]').forEach(b=>b.onclick=()=>{
  eyeSide=b.dataset.eye;navigate('eyes',eyeSide==='both'?'eye_l':eyeSide);
});
$('eyeShape').onclick=()=>{
  $('showPoints').classList.add('on');$('showPoints').setAttribute('aria-pressed','true');
  layer='landmark';markerName=null;
  navigate('face',eyeSide==='eye_r'&&!$('mirror').checked?'eye_r':'eye_l');
};
$('pointChoice').onchange=()=>{markerName=$('pointChoice').value;navigate('face',region)};
document.querySelectorAll('[data-layer]').forEach(b=>b.onclick=()=>{
  layer=b.dataset.layer;navigate('face',region);
});
document.querySelectorAll('[data-area]').forEach(b=>b.onclick=()=>{
  if(b.dataset.area!==areaFor(tab))navigate(b.dataset.area==='body'?'measure':b.dataset.area,null);
});
document.querySelectorAll('[data-tab]').forEach(b=>b.onclick=()=>navigate(b.dataset.tab,null));
view.onPick((mode,r)=>!playing&&navigate(mode,$('mirror').checked?r.replace(/_r$/,'_l'):r));
function failed(e){$('loader').hidden=false;$('loader').textContent=e.message;$('status').textContent='载入失败'}
await refresh();
setInterval(refresh,1000);
document.addEventListener('visibilitychange',refresh);
