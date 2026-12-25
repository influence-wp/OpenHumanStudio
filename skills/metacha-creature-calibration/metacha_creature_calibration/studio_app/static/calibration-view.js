import * as T from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';

export const layers = {core:'#00efff', dependent:'#ffbc32', surface:'#ff5588'};
export const angles = {
  front:[0,0,1], back:[0,0,-1], left:[1,0,0], right:[-1,0,0],
  top:[0,1,0], bottom:[0,-1,0], oblique:[1,.45,1], below:[-1,-.65,1]
};
export function tint(name) {
  let hash = 7;
  for(const ch of name) hash = (hash*31 + ch.codePointAt(0)) >>> 0;
  return new T.Color().setHSL((hash*.61803398875)%1, .56, .58, T.SRGBColorSpace);
}

function decode(data, type) {
  const raw = atob(data), bytes = new Uint8Array(raw.length);
  for (let i=0; i<raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return new type(bytes.buffer);
}

// A dark rim keeps a landmark legible on the region colours.
const disk=document.createElement('canvas');
disk.width=disk.height=32;
const ink=disk.getContext('2d');
ink.arc(16,16,16,0,2*Math.PI);
ink.fillStyle='#fff';ink.fill();
ink.lineWidth=7;ink.stroke();
const markerMap=new T.CanvasTexture(disk);

function disposeGroup(group) {
  for (const o of [...group.children]) {
    o.geometry.dispose();
    o.material.dispose();
    group.remove(o);
  }
}

export class View {
  constructor(element) {
    this.el = element;
    this.renderer = new T.WebGLRenderer({alpha:true, antialias:true});
    this.renderer.setPixelRatio(Math.min(devicePixelRatio,2));
    this.canvas = this.renderer.domElement;
    element.append(this.canvas);
    this.camera = new T.OrthographicCamera(-1,1,1,-1,.01,100);
    this.camera.position.z = 4;
    this.scene = new T.Scene();
    this.group = new T.Group();
    this.bones = new T.Group();
    const light = new T.DirectionalLight(0xfff7f0,2.2);
    light.position.set(3,5,5);
    this.camera.add(light);
    this.scene.add(this.camera, this.group, new T.HemisphereLight(0xf0f6ff,0xcddaff,1.75));
    this.group.add(this.bones);
    this.controls = new OrbitControls(this.camera,this.canvas);
    this.controls.minZoom = .25;
    this.controls.maxZoom = 25;
    this.controls.addEventListener('change',()=>{
      this.draw();
      if (this.peer && !this.peer.el.hidden) this.peer.sync(this);
    });
    new ResizeObserver(()=>this.resize()).observe(element);
  }

  resize() {
    const w=this.el.clientWidth,h=this.el.clientHeight;
    if(!w || !h) return;
    this.renderer.setSize(w,h);
    const size = Math.max(1.23, 1.06*h/w);
    Object.assign(this.camera,{left:-size*w/h, right:size*w/h, top:size, bottom:-size});
    this.camera.updateProjectionMatrix();
    this.draw();
  }

  sync(other) {
    this.camera.position.copy(other.camera.position);
    this.camera.quaternion.copy(other.camera.quaternion);
    this.camera.up.copy(other.camera.up);
    this.camera.zoom=other.camera.zoom;
    this.controls.target.copy(other.controls.target);
    this.camera.updateProjectionMatrix();
    this.draw();
  }

  preset(name) {
    const [x,y,z]=angles[name];
    this.camera.position.set(x,y,z).setLength(4);
    this.camera.up.set(0,0,0);
    if(Math.abs(y)===1) this.camera.up.z=-1;
    else this.camera.up.y=1;
    this.camera.zoom=1;
    this.camera.updateProjectionMatrix();
    this.controls.target.set(0,0,0);
    this.camera.lookAt(this.controls.target);
    this.controls.update();
    this.draw();
    if(this.peer) this.peer.sync(this);
  }

  update(data) {
    if (data.vertices) {
      if (this.mesh) {
        this.group.remove(this.mesh);
        this.mesh.geometry.dispose();
        this.mesh.material.dispose();
      }
      const g = new T.BufferGeometry();
      const pos = decode(data.vertices,Float32Array);
      g.setAttribute('position',new T.BufferAttribute(pos,3));
      g.setAttribute('color',new T.BufferAttribute(new Float32Array(pos.length),3));
      g.setIndex(new T.BufferAttribute(decode(data.faces,Uint32Array),1));
      g.computeVertexNormals();
      g.computeBoundingBox();
      const span=g.boundingBox.getSize(new T.Vector3());
      const scale=2/Math.max(span.x,span.y,span.z);
      this.group.rotation.x=data.up==='Z' ? -Math.PI/2 : 0;
      this.group.scale.setScalar(scale);
      g.boundingBox.getCenter(this.group.position).applyQuaternion(this.group.quaternion).multiplyScalar(-scale);
      this.mesh=new T.Mesh(g,new T.MeshStandardMaterial({vertexColors:true,side:T.DoubleSide,roughness:.8}));
      this.group.add(this.mesh);
    }
    this.regions=data.regions.map(r=>({...r, ids:decode(r.ids,Uint32Array), w:decode(r.w,Float32Array)}));
    this.joints=data.joints||[];
    this.landmarks=data.landmarks||{};
  }

  style(selected,mode,visible) {
    if(!this.mesh) return;
    const g=this.mesh.geometry;
    const attr=g.attributes.color;
    const color=attr.array;
    const sum=new Float32Array(attr.count);
    const base=new T.Color('#576677'), hot=new T.Color('#50efc5');
    color.fill(0);
    const has=this.regions.some(r=>r.name===selected);
    for(const r of this.regions) {
      const col=tint(r.name);
      if(mode==='weight' && has) col.copy(r.name===selected ? hot : base);
      if(mode==='gray'||mode==='wire') col.set('#bfc9d1');
      for(let i=0;i<r.ids.length;i++){
        const j=r.ids[i],w=r.w[i];
        sum[j]+=w;
        color[3*j]+=col.r*w;
        color[3*j+1]+=col.g*w;
        color[3*j+2]+=col.b*w;
      }
    }
    for(let j=0;j<sum.length;j++){
      if(!sum[j]) attr.setXYZ(j,.6,.07,.1);
      else for(let a=0;a<3;a++) color[3*j+a]/=sum[j];
    }
    attr.needsUpdate=true;
    this.mesh.material.wireframe=mode==='wire';
    disposeGroup(this.bones);
    // Offset sloping faces by the dot radius in pixels to prevent half-clipped markers.
    const material=this.mesh.material;
    material.polygonOffset=visible.has('mark') && !!this.markerLayer;
    material.polygonOffsetFactor=6*this.renderer.getPixelRatio();
    material.polygonOffsetUnits=1;
    const points=(values,c,size,mark=false)=>{
      if(!values.length)return;
      const buf=new T.BufferGeometry();
      buf.setAttribute('position',new T.Float32BufferAttribute(values,3));
      const dots=new T.Points(buf,new T.PointsMaterial({color:c,size,sizeAttenuation:false,
        depthTest:mark && !!this.markerLayer,depthWrite:false,map:mark?markerMap:null,alphaTest:.4}));
      dots.renderOrder=3;
      this.bones.add(dots);
    };
    for (const role of visible) {
      const ends=[],dots=[];
      for(const j of this.joints) {
        if (j.role!==role) continue;
        dots.push(...j.xyz);
        if(j.parent>=0 && this.joints[j.parent]) ends.push(...this.joints[j.parent].xyz,...j.xyz);
      }
      const buf=new T.BufferGeometry();
      buf.setAttribute('position',new T.Float32BufferAttribute(ends,3));
      const lines=new T.LineSegments(buf,new T.LineBasicMaterial({color:layers[role],depthTest:false}));
      lines.renderOrder=2;
      this.bones.add(lines);
      points(dots,layers[role],6);
    }
    if(visible.has('mark')) {
      const p=g.attributes.position.array;
      const layer=this.markerLayer, tags=Object.entries(this.landmarks).filter(([k])=>
        layer?k.startsWith(layer+'.'):!k.startsWith('detail.')&&!k.startsWith('handle.'));
      points(tags.flatMap(([,i])=>Array.from(p.slice(i*3,i*3+3))),
        layer==='detail'?'#ffb556':layer?'#1ce6c4':'#ffffff',layer==='detail'?9:12,true);
      const i=this.landmarks[this.marker];
      if(i!=null)points(p.slice(i*3,i*3+3),'#ff3366',15,true);
    }
    this.draw();
  }

  draw(){this.renderer.render(this.scene,this.camera)}

  // Map world-space vertices and pointer samples to the same square raster.
  projection() {
    const w=this.el.clientWidth,h=this.el.clientHeight;
    const scale=448/Math.max(w,h);
    this.draw();
    const m=new T.Matrix4().multiplyMatrices(this.camera.projectionMatrix,this.camera.matrixWorldInverse)
      .multiply(this.group.matrixWorld).elements;
    const row=(i,factor)=>[0,4,8,12].map(j=>m[i+j]*factor);
    const x=row(0,scale*w/2), y=row(1,-scale*h/2);
    x[3]+=224;y[3]+=224;
    return {view:[x,y,row(2,-1)],scale,point:([u,v])=>[224+(u-w/2)*scale,224+(v-h/2)*scale]};
  }
}
