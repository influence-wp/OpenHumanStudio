import * as T from 'three';
import {placePoints} from './metacha-points.js';
import {bindMaterial,settings,surfacePainter} from './metacha-appearance.js';
import {smoothDisplay,buildTeeth,updateTeeth,hairCards,decode} from './metacha-surface.js';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';

const $ = id => document.getElementById(id);
const unpack = (str, type = Uint32Array) => new type(Uint8Array.from(atob(str), c => c.charCodeAt(0)).buffer);
const vector = (x=0,y=0,z=0) => new T.Vector3(x,y,z);
const scene = new T.Scene(), camera = new T.OrthographicCamera(-1,1,1,-1,.001,60);
const renderer = new T.WebGLRenderer({canvas:$('canvas'),antialias:true,alpha:true,preserveDrawingBuffer:true});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.autoUpdate = false;
renderer.shadowMap.type = T.PCFSoftShadowMap;
// A small linear HDR reflection environment with rectangular studio lights.
function reflectionStudio(){
  const width=512,height=256,pixels=new Float32Array(width*height*4);
  for(let j=0;j<height;j++)for(let i=0;i<width;i++){
    const lon=((i+.5)/width-.5)*2*Math.PI,lat=((j+.5)/height-.5)*Math.PI;
    const x=Math.cos(lon)*Math.cos(lat),y=Math.sin(lat),z=Math.sin(lon)*Math.cos(lat);
    const left=z>0&&Math.abs(x+.52)<.225&&Math.abs(y-.5)<.265?8:0;
    const right=z>0&&Math.abs(x-.62)<.105&&Math.abs(y-.22)<.51?3.3:0;
    const rim=z<0&&y>.48&&y<.77?2.4:0;
    const key=.055+.14*Math.max(0,y)+left+rim;
    const off=(j*width+i)*4;
    pixels[off]=key+right*.77;pixels[off+1]=key*.965+right*.91;
    pixels[off+2]=key*.94+right;pixels[off+3]=1;
  }
  const env=new T.DataTexture(pixels,width,height,T.RGBAFormat,T.FloatType);
  env.mapping=T.EquirectangularReflectionMapping;env.needsUpdate=true;
  return env;
}
renderer.toneMapping=T.NeutralToneMapping;
renderer.toneMappingExposure=.79;
scene.environment=reflectionStudio();
scene.environmentIntensity=.54;
const orbit = new OrbitControls(camera,renderer.domElement);
orbit.minZoom = .32; orbit.maxZoom = 14; orbit.zoomSpeed=.8;
const hemi=new T.HemisphereLight(0xf4f7ff,0xa9a4a0,.58);
scene.add(hemi);
function light(color, power, pos) {
  const source = new T.DirectionalLight(color,power);
  source.position.set(...pos);
  scene.add(source);
  return source;
}
const key = light(0xfff7ef,2.15,[-4.6,3.2,4]);
key.castShadow = true;
Object.assign(key.shadow.camera,{left:-2,right:2,top:3,bottom:-1,near:.1,far:15});
key.shadow.mapSize.set(2048,2048); key.shadow.normalBias=.0026; key.shadow.bias=-.00012;
const fill=light(0xd2e7ff,.57,[4,2,2]);
const rim=light(0xdce7ff,1.86,[1,3,-4]);
const clayMode=()=>$('lighting').value==='clay';
const floor = new T.Mesh(new T.PlaneGeometry(24,24),new T.ShadowMaterial({opacity:.29}));
floor.rotation.x = -Math.PI/2; floor.position.y = -.0005; floor.receiveShadow=true; scene.add(floor);
const grid = new T.GridHelper(4,40,0x7b8490,0x626d79);
grid.material.transparent=true; grid.material.opacity=.17;
scene.add(grid);
const clay = new T.MeshStandardMaterial({roughness:.75,metalness:0,vertexColors:true,side:T.DoubleSide});
bindMaterial(clay);
let teeth,style,mouth,surface,appearance={},mapped,lashes;
const wireMaterial = new T.MeshBasicMaterial({transparent:true,opacity:.36,color:0x354656,wireframe:true});
const mesh = new T.Mesh(new T.BufferGeometry(),clay);
const wire = new T.Mesh(mesh.geometry,wireMaterial);
mesh.castShadow=true;mesh.receiveShadow=true;
scene.add(mesh,wire);mesh.visible=wire.visible=false;
const skeleton = new T.LineSegments(new T.BufferGeometry(),new T.LineBasicMaterial({vertexColors:true,depthTest:false,transparent:true}));
const contour = new T.Line(new T.BufferGeometry(),new T.LineBasicMaterial({color:0xffc873,depthTest:false,transparent:true}));
const marks = new T.Points(new T.BufferGeometry(),new T.PointsMaterial({color:0xffce89,size:6,sizeAttenuation:false,transparent:true,depthTest:false}));
const supports = new T.Group();
const dot = new T.Mesh(new T.SphereGeometry(1,12,8),new T.MeshBasicMaterial({color:0xf74c8c}));
skeleton.renderOrder=1;contour.renderOrder=marks.renderOrder=supports.renderOrder=2;
supports.visible=skeleton.visible=marks.visible=contour.visible=false;
scene.add(skeleton,supports,contour,marks);
let data, body, face, ids, pos, joints, colors, tab, selected, label, focus, worldSpan=2, direction='free', tip;
const color = hex => new T.Color(hex);
const boneColors=[color('#8ce6ff'),color('#ffc274'),color('#fa85b4')];
const neutral=color('#cac6be'), inactive=color('#727985'), mint=color('#61d8c0');
const point = i=>vector().fromArray(pos,3*i);
const setGeom = (obj,pts)=>{
  obj.geometry.dispose();
  obj.geometry = new T.BufferGeometry().setFromPoints(pts);
};
export function positionPoints(preview=false){
  placePoints(camera,mesh.geometry,preview===true);
}
function draw(preview=false){
  if(supports.visible) {
    const radius=4.5*worldSpan/(camera.zoom*Math.max(1,$('stage').clientHeight));
    for(const marker of supports.children)marker.scale.setScalar(radius);
  }
  if(mapped){
    const show=mesh.visible&&!$('weights').classList.contains('on')&&!wire.visible;
    mapped.visible=show;
    if(lashes)lashes.visible=show&&!clayMode();
    if(show){
      mapped.geometry.userData.sync();
      mesh.visible=false;
    }
    renderer.render(scene,camera);
    if(show)mesh.visible=true;
  }else renderer.render(scene,camera);
  positionPoints(preview);
  $('tooltip').hidden=!tip;
  if(tip){
    const p=tip.clone().project(camera), w=$('stage').clientWidth, h=$('stage').clientHeight;
    $('tooltip').style.left=Math.max(85,Math.min(w-85,(p.x+1)*w/2))+'px';
    $('tooltip').style.top=Math.max(96,Math.min(h-54,(1-p.y)*h/2))+'px';
  }
}
orbit.addEventListener('change',draw);
orbit.addEventListener('start',()=>document.querySelectorAll('[data-view]').forEach(b=>b.classList.remove('on')));
function resize(){
  const w=$('stage').clientWidth,h=$('stage').clientHeight, dx=worldSpan*w/h/2;
  renderer.setSize(w,h,false);
  Object.assign(camera,{left:-dx,right:dx,top:worldSpan/2,bottom:-worldSpan/2});
  camera.updateProjectionMatrix();
  draw();
}
new ResizeObserver(()=>{
  if(pos&&camera.zoom===1&&document.querySelector('[data-view].on'))frame();
  else resize();
}).observe($('stage'));
export function frame(which=focus,view=direction){
  if (!pos) return;
  focus=which;direction=view;
  fitOral();
  const head=which==='head', animal=data.kind!=='humanoid';
  const box=new T.Box3();
  if(which==='teeth'){
    teeth.updateMatrixWorld(true);
    box.setFromObject(teeth.children[0],true);
    if(teeth.children[1]?.visible)box.expandByObject(teeth.children[1],true);
    box.expandByScalar(.004*teeth.scale.x);
  }else if(which==='eyes'){
    for(const sphere of data.spheres)for(const i of sphere)box.expandByPoint(point(i));
    for(const rows of data.surfaces)for(const row of rows)for(const i of row)box.expandByPoint(point(i));
    if(box.isEmpty())return frame('head',view);
    box.expandByScalar(box.getSize(vector()).x*.18);
  }else if(head) {
    for(const r of face) if(r.name!=='cranium') for(let k=0;k<r.ids.length;k++) if(r.w[k]>.15)box.expandByPoint(point(r.ids[k]));
    if(box.isEmpty())for(const i of ids)box.expandByPoint(point(i));
    if(!animal)for(const i of ids)box.max.y=Math.max(box.max.y,pos[3*i+1]);
    if(lashes&&style?.hair?.style){
      const hair=lashes.children[1];
      if(hair)box.expandByObject(hair,true);
    }
  }else box.setFromBufferAttribute(mesh.geometry.getAttribute('position'));
  const aim=box.getCenter(vector());
  const eye=({front:vector(0,0,1),side:vector(1,0,0),back:vector(0,0,-1),
    free:animal ? (head?vector(.77,.15,1):vector(1,.22,.58)) : vector(.37,head ? .06:.13,1)})[view].normalize();
  const span=box.getSize(vector());
  const w=$('stage').clientWidth,h=$('stage').clientHeight;
  const right=vector(eye.z,0,-eye.x).normalize(),up=eye.clone().cross(right);
  const spanOn=d=>Math.abs(d.x)*span.x+Math.abs(d.y)*span.y+Math.abs(d.z)*span.z;
  worldSpan=Math.max(spanOn(right)*h/w*1.13,spanOn(up)*Math.max(head?1.12:1.16,h/Math.max(h-142,h*.60)));
  camera.zoom=1;
  camera.position.copy(eye.multiplyScalar(worldSpan*2+4).add(aim));
  orbit.target.copy(aim);orbit.update();
  $('head').classList.toggle('on',head);$('fit').classList.toggle('on',which==='body');
  $('closeEyes').classList.toggle('on',which==='eyes');$('closeTeeth').classList.toggle('on',which==='teeth');
  document.querySelectorAll('[data-view]').forEach(b=>b.classList.toggle('on',b.dataset.view===view));
  resize();
  paint();
}
function unpackRegion(r, map){
  const idx=unpack(r.ids);
  return {...r,ids:map?idx.map(i=>map[i]):idx,w:unpack(r.w,Float32Array)};
}
export function install(topology){
  data=topology;ids=unpack(data.head);
  body=data.body.map(r=>unpackRegion(r));face=data.face.map(r=>unpackRegion(r,ids));
  mesh.geometry.dispose();
  mesh.geometry=new T.BufferGeometry();
  mesh.geometry.setIndex(new T.BufferAttribute(unpack(data.faces),1));
  wire.geometry=mesh.geometry;
  if(teeth){
    scene.remove(teeth);
    for(const part of teeth.children){
      part.geometry.dispose();part.material.dispose();
    }
  }
  if(mapped){scene.remove(mapped);mapped.geometry.dispose();mapped=null}
  if(lashes){scene.remove(lashes);for(const c of lashes.children){c.geometry.dispose();c.material.dispose()}lashes=null}
  const redraw=()=>{if(pos&&data===topology)draw()};
  surface=surfacePainter(data,mesh.geometry,ids,redraw);
  lashes=hairCards(data.surface,redraw);
  if(lashes)scene.add(lashes);
  teeth=buildTeeth(data.dental,redraw);teeth.visible=false;scene.add(teeth);
  appearance={};style=settings(data,appearance);mouth=null;
  pos=null;tip=null;focus='body';direction='free';
  mesh.visible=wire.visible=supports.visible=skeleton.visible=marks.visible=contour.visible=false;
}
export function update(packet,look=appearance){
  const oldHair=style?.hair?.style;
  pos=packet.vertices;joints=packet.joints;mouth=packet.meta.mouth;
  appearance=look;style=settings(data,look);
  fitOral();
  const g=mesh.geometry;
  if(!g.attributes.position){
    colors=new Float32Array(pos.length);
    g.setAttribute('position',new T.BufferAttribute(pos.slice(),3).setUsage(T.DynamicDrawUsage));
    g.setAttribute('color',new T.BufferAttribute(colors,3));
  }else{
    g.attributes.position.array.set(pos);
    g.attributes.position.needsUpdate=true;
  }
  g.computeBoundingSphere();g.computeVertexNormals();
  palette();
  if(!mapped){
    mapped=new T.Mesh(smoothDisplay(g,data.surface),clay);
    mapped.castShadow=mapped.receiveShadow=true;scene.add(mapped);
  }
  if(lashes)lashes.userData.refresh(style,pos,mouth?.scale[0]??1,true);
  mesh.visible=focus!=='teeth';
  if(focus==='head'&&camera.zoom===1&&oldHair!==style.hair?.style)frame();
  renderer.shadowMap.needsUpdate=true;
}
// Both meshes are already skinned in world coordinates, including the jaw and tongue.
function posedMesh(xyz,rotation){
  const g=mesh.geometry,attr=g.attributes.position;
  const points=xyz.subarray(0,attr.array.length),oral=xyz.subarray(attr.array.length);
  if(oral.length!==teeth.userData.source.attributes.position.array.length)throw Error('口腔顶点数不匹配');
  attr.array.set(points);attr.needsUpdate=true;g.computeVertexNormals();g.computeBoundingSphere();
  teeth.userData.pose(points,oral);
  lashes?.userData.refresh(style,points,mouth.scale[0],true,rotation);
  renderer.shadowMap.needsUpdate=true;
}
export function previewExpression(xyz){
  posedMesh(xyz);
  teeth.children[1].visible=focus==='teeth';
  skeleton.visible=supports.visible=marks.visible=contour.visible=false;
  draw(true);
}
export function renderPose(xyz,rotation,views,travel){
  posedMesh(xyz,new T.Matrix3().set(...rotation));
  mapped.geometry.userData.sync();
  const [width,height]=[Math.max(...views.map(v=>v.x+v.w)),Math.max(...views.map(v=>v.y+v.h))];
  if(renderer.domElement.width!==width||renderer.domElement.height!==height){
    renderer.setPixelRatio(1);renderer.setSize(width,height,false);
  }
  grid.position.set(-travel[0]%.1,0,-travel[2]%.1);
  mesh.visible=wire.visible=supports.visible=skeleton.visible=marks.visible=contour.visible=false;
  renderer.setScissorTest(true);
  let isolated=null;
  for(const {x,y,w,h,center,axis,up,span,kind} of views){
    grid.visible=floor.visible=kind==='body';
    const oralOnly=kind==='mouth';
    if(isolated!==oralOnly){
      isolated=oralOnly;
      mapped.visible=!isolated;
      if(lashes)lashes.visible=!isolated;
      teeth.children[1].visible=isolated;
      renderer.shadowMap.needsUpdate=true;
    }
    const dx=span*w/(2*h);
    Object.assign(camera,{left:-dx,right:dx,top:span/2,bottom:-span/2,zoom:1});
    camera.up.fromArray(up);
    camera.position.fromArray(axis).normalize().multiplyScalar(4).add(vector(...center));
    camera.lookAt(...center);camera.updateProjectionMatrix();
    renderer.setViewport(x,height-y-h,w,h);renderer.setScissor(x,height-y-h,w,h);
    renderer.render(scene,camera);
  }
  renderer.setScissorTest(false);
}

export function preview(packet,text){
  pos=packet.vertices;joints=packet.joints;label=text;
  const g=mesh.geometry;
  g.attributes.position.array.set(pos);
  g.attributes.position.needsUpdate=true;
  g.computeVertexNormals();
  if(lashes)lashes.userData.refresh(style,pos,mouth?.scale[0]??1,true);
  paint(true);
}
function line(spec){
  const pts=spec.triangles.length ? spec.triangles.map(([indices,ws])=>indices.reduce((p,i,k)=>p.addScaledVector(point(i),ws[k]),vector()))
    : spec.edges.length ? spec.edges.map(([i,j,w])=>point(j).lerp(point(i),w)) : spec.ids.map(point);
  if(!pts.length || spec.kind==='semantic')return;
  const ring=spec.kind==='circumference',axis=spec.kind==='axis'||spec.kind==='height';
  const ink=axis?'#fd86ad':ring?'#32edce':'#ffc76a';
  if(ring)pts.push(pts[0]);
  if(axis && pts.length===2){
    // Keep the ruler parallel to the measured axis even when the two landmarks are offset.
    const [a,b]=pts,n=spec.axis??1,side=n===0?1:0;
    const box=new T.Box3().setFromBufferAttribute(mesh.geometry.getAttribute('position'));
    const tick=box.getSize(vector()).getComponent(n)*.012;
    const from=b.clone().setComponent(n,a.getComponent(n)),to=b.clone();
    const outer=box.max.getComponent(side)+tick*3;
    from.setComponent(side,outer);to.setComponent(side,outer);
    const cap=(p,d)=>p.clone().setComponent(side,outer+d*tick);
    pts.splice(0,2,cap(from,-1),cap(from,1),from,to,cap(to,1),cap(to,-1));
    tip=from.clone().lerp(to,.5);
  }else tip=pts[Math.floor(pts.length/2)].clone();
  setGeom(contour,pts);contour.visible=true;
  contour.material.color.set(ink);
  $('tooltip').style.color=ink;
  $('tooltip').style.borderColor=ink+'80';
  $('tooltip').textContent=label;
}
function palette(){
  if(surface(style,colors,clayMode()||$('weights').classList.contains('on'))){
    mesh.geometry.attributes.color.needsUpdate=true;
    return;
  }
  for(let i=0;i<pos.length/3;i++)neutral.toArray(colors,3*i);
  for (const sphere of data.spheres){
    const center=sphere.reduce((p,i)=>p.add(point(i)),vector()).divideScalar(sphere.length);
    for(const i of sphere){
      const normal=point(i).sub(center).normalize();
      color(normal.z>.975?'#34312b':normal.z>.89?'#837256':'#dbd6d0').toArray(colors,3*i);
    }
  }
  for(const rows of data.surfaces) rows.forEach((row,y)=>row.forEach((i,x)=>{
    let d=Math.hypot(.68*(x-(row.length-1)/2),y-(rows.length-1)/2);
    color(d<2?'#241e1c':d<3.6?'#795339':'#43302b').toArray(colors,3*i);
  }));
  if($('weights').classList.contains('on')){
    const groups=tab==='face'?face:body;
    const fields=groups.filter(r=>r.name===selected || ($('mirror').checked && r.peer===selected));
    const heat = fields.length>0;
    const m=new Float32Array(colors.length);
    if(heat) for(let i=0;i<pos.length/3;i++)inactive.toArray(colors,3*i);
    for(const [k,r] of (heat ? fields : groups).entries()){
      const col=heat ? mint : new T.Color().setHSL((k*.618+.31)%1,.51,.53);
      const delta=col.clone().sub(heat?inactive:neutral).toArray();
      for(let j=0;j<r.ids.length;j++) {
        const i=r.ids[j]*3,w=r.w[j];
        for(let d=0;d<3;d++)m[i+d]+=w*delta[d];
      }
    }
    for(let i=0;i<colors.length;i++)colors[i]+=m[i];
  }
  mesh.geometry.getAttribute('color').needsUpdate=true;
}
function paint(preview=false){
  if(!pos)return;
  if(!preview)palette();
  tip=null;contour.visible=false;marks.visible=false;
  const isolated=focus==='teeth';
  mesh.visible=!isolated;
  const showMouth=isolated||(!clayMode()&&!$('weights').classList.contains('on')&&!$('wire').classList.contains('on'));
  if(teeth.visible!==showMouth)renderer.shadowMap.needsUpdate=true;
  teeth.visible=showMouth;
  grid.visible=floor.visible=!isolated;
  $('closeEyes').hidden=tab!=='eyes';$('closeTeeth').hidden=tab!=='teeth';
  $('weights').hidden=$('bones').hidden=isolated;
  const lines=$('wire').classList.contains('on');
  wire.visible=lines&&!isolated;
  for(const part of teeth.children)part.material.wireframe=lines;
  skeleton.visible=!isolated&&$('bones').classList.contains('on');
  $('legend').hidden=!skeleton.visible;
  supports.visible=skeleton.visible;
  if(skeleton.visible) {
    const lines=[],rgb=[],present=[0,0,0];
    supports.clear();
    data.parents.forEach((parent,i)=>{
      if(focus==='head' && !data.headJoints.includes(i))return;
      const type=data.core.includes(i)?0:data.dependent.includes(i)?1:2;
      present[type]++;
      const end=vector().fromArray(joints,i*3);
      // Depth-tested markers keep the opposite side and parent links off the face.
      if(type===2){
        const marker=dot.clone();
        marker.position.copy(end);
        supports.add(marker);
        return;
      }
      if(parent<0 || (focus==='head' && !data.headJoints.includes(parent)))return;
      lines.push(vector().fromArray(joints,parent*3),end);
      const col=boneColors[type];
      rgb.push(...col.toArray(),...col.toArray());
    });
    setGeom(skeleton,lines);
    skeleton.geometry.setAttribute('color',new T.Float32BufferAttribute(rgb,3));
    if(!preview)$('legend').replaceChildren();
    ['核心骨','依赖骨','贴表骨'].forEach((s,i)=>{
      if(!present[i]||preview)return;
      const b=document.createElement('b'); b.style.color='#'+boneColors[i].getHexString();
      b.textContent=s+' '+present[i];$('legend').append(b);
    });
  }
  if(tab==='measure'){
    const spec=data.measures.find(m=>m.name===selected);
    if(spec)line(spec);
  }else if(tab==='face' && !data.markers?.length && selected in data.poles){
    const r=face.find(r=>r.name===selected);
    const anchors=[point(ids[data.poles[selected]])];
    if($('mirror').checked && r.peer in data.poles)anchors.push(point(ids[data.poles[r.peer]]));
    setGeom(marks,anchors);marks.visible=true;
  }
  draw(preview);
}
export function applyLook(look){
  const oldHair=style?.hair?.style;
  appearance=look;style=settings(data,look);
  if(lashes)lashes.userData.refresh(style,pos,mouth?.scale[0]??1,false);
  if(focus==='head'&&camera.zoom===1&&oldHair!==style.hair?.style)return frame();
  fitOral();
  paint();
}
export function inspect(mode,name,text){
  tab=mode;selected=name;label=text;paint();
}
for(const k of ['wire','weights','bones']) $(k).onclick=()=>{$(k).classList.toggle('on');paint()};
function fitOral(){
  if(!mouth||!teeth?.children.length)return;
  const isolated=focus==='teeth';
  const gap=isolated?Number($('archGap').value)/1000:0;
  if(updateTeeth(teeth,style,mouth,gap))renderer.shadowMap.needsUpdate=true;
  teeth.userData.fitTongue(pos,mouth,gap,isolated&&$('tongue').classList.contains('on'));
}
$('tongue').onclick=()=>{
  const on=$('tongue').classList.toggle('on');
  $('tongue').setAttribute('aria-pressed',String(on));
  $('tongue').textContent=on?'隐藏舌头':'显示舌头';
  if(focus!=='teeth')frame('teeth','front');else{fitOral();draw()}
};
$('lighting').onchange=()=>{
  const mode=$('lighting').value;
  const side=mode==='side',soft=mode==='soft';
  key.position.set(...(side?[-7,1.8,1.4]:soft?[-1,4,6]:[-4.6,3.2,4]));
  key.intensity=side?2.9:soft?1.15:2.15;
  fill.intensity=side?.18:soft?.64:.57;
  rim.intensity=side?2.4:soft?.85:1.86;
  hemi.intensity=side?.32:soft?1.:.58;
  scene.environmentIntensity=side?.33:soft?.72:.54;
  renderer.shadowMap.needsUpdate=true;
  paint();
};
$('fit').onclick=()=>frame('body');$('head').onclick=()=>frame('head');
$('closeEyes').onclick=()=>frame('eyes','front');$('closeTeeth').onclick=()=>frame('teeth','front');
$('archGap').oninput=()=>{if(focus!=='teeth')frame('teeth','front');else{fitOral();draw()}};
document.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>frame(focus,b.dataset.view));
export function onPick(select){
  const raycaster=new T.Raycaster();
  let start;
  $('canvas').addEventListener('pointerdown',ev=>{start=[ev.clientX,ev.clientY]});
  $('canvas').addEventListener('click',ev=>{
    if(!pos||!start||['eyes','teeth','look'].includes(tab)||Math.hypot(ev.clientX-start[0],ev.clientY-start[1])>4)return;
    const b=$('canvas').getBoundingClientRect();
    raycaster.setFromCamera(new T.Vector2(2*(ev.clientX-b.left)/b.width-1,1-2*(ev.clientY-b.top)/b.height),camera);
    const hit=raycaster.intersectObject(mesh)[0]; if(!hit)return;
    let best=0, picked;
    const target=tab==='face'?face:body;
    for(const r of target){
      const k=r.ids.indexOf(hit.face.a);
      if(k!==-1 && r.w[k]>best){picked=r.name;best=r.w[k]}
    }
    if(picked)select(tab==='face'?'face':'body',picked);
  });
}
export function saveOBJ(name){
  if(!pos)return;
  const rows=['# MetaCha neutral, metres'];
  let offset=1,tex=1;
  function append(object,xyz,tri,uv){
    rows.push('o '+object);
    for(let i=0;i<xyz.length;i+=3)rows.push('v '+xyz[i]+' '+xyz[i+1]+' '+xyz[i+2]);
    if(uv)for(let i=0;i<uv.length;i+=2)rows.push('vt '+uv[i]+' '+uv[i+1]);
    const idx=i=>(tri[i]+offset)+(uv?'/'+(tex+i):'');
    for(let i=0;i<tri.length;i+=3)rows.push('f '+idx(i)+' '+idx(i+1)+' '+idx(i+2));
    offset+=xyz.length/3;
    if(uv)tex+=uv.length/2;
  }
  append(name,pos,mesh.geometry.index.array,data.surface&&decode(data.surface.uv));
  if(teeth.userData.source&&mouth){
    updateTeeth(teeth,style,mouth,0);
    const src=teeth.userData.source;
    const xyz=src.attributes.position.array.slice();
    for(let i=0;i<xyz.length;i++)xyz[i]=xyz[i]*mouth.scale[i%3]+mouth.origin[i%3];
    append('teeth_oral',xyz,src.index.array,decode(data.dental.uv));
    fitOral();
  }
  const a=document.createElement('a');
  a.download=name+'.obj';a.href=URL.createObjectURL(new Blob([rows.join('\n')],{type:'text/plain'}));a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}
