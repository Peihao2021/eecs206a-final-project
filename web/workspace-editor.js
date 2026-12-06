// Edit a captured camera frame. All persisted coordinates and drag deltas are in base_link.
export function bindWorkspaceEditor({ api, act, toast, defaultSupplySize }) {
  const $ = s => document.querySelector(s);
  const canvas = $('#areaCanvas'), ctx = canvas.getContext('2d');
  const coords = [$('#areaX'), $('#areaY'), $('#areaYaw')];
  const radios = [...document.querySelectorAll('input[name=area]')];
  const selected = () => radios.find(r => r.checked).value;
  const colours = { build: '#79e8a4', supply: '#71baff' };
  let frame, areas, image, drag, opening = 0;
  function map(matrix, x, y) {
    const v = matrix.map(row => row[0] * x + row[1] * y + row[2]);
    return v[2] > 1e-8 ? [v[0] / v[2], v[1] / v[2]] : null;
  }
  function point(area, dx, dy) {
    const a = area.yaw_deg * Math.PI / 180, c = Math.cos(a), s = Math.sin(a);
    return map(frame.projection, area.center[0] + c*dx - s*dy, area.center[1] + s*dx + c*dy);
  }
  function outline(area) {
    const [w,h] = area.size.map(n => n/2);
    return [[-w,-h],[w,-h],[w,h],[-w,h]].map(([x,y]) => point(area,x,y));
  }
  function rotateHandle(area) {
    // Keep the handle inside the box, including on partly cropped table views.
    return point(area, area.size[0] * 0.34, 0);
  }
  function draw() {
    if (!frame) return;
    ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
    const activeName = selected();
    for (const name of [activeName === 'build' ? 'supply' : 'build', activeName]) {
      const area = areas[name], corners = outline(area), center = point(area,0,0);
      if (!center || corners.some(p => !p)) continue;
      const col = colours[name], active = name === selected();
      ctx.strokeStyle = col; ctx.fillStyle = active ? col+'28' : col+'13'; ctx.lineWidth = active ? 3 : 1.5;
      ctx.beginPath(); ctx.moveTo(...corners[0]); corners.slice(1).forEach(p => ctx.lineTo(...p)); ctx.closePath(); ctx.fill(); ctx.stroke();
      ctx.fillStyle = col; ctx.beginPath(); ctx.arc(...center,4,0,Math.PI*2); ctx.fill();
      ctx.font = 'bold 14px sans-serif'; ctx.fillText(name,center[0]+6,center[1]-8);
      if (active) {
        const h = rotateHandle(area);
        if (!h) continue;
        ctx.beginPath(); ctx.moveTo(...center); ctx.lineTo(...h); ctx.stroke();
        ctx.beginPath(); ctx.arc(...h,9,0,Math.PI*2); ctx.fillStyle='#13212c'; ctx.fill(); ctx.stroke();
        ctx.fillStyle=col; ctx.fillText('+X',h[0]+11,h[1]+4);
        if (name === 'build') {
          ctx.font = '12px sans-serif';
          ['−X −Y', '+X −Y', '+X +Y', '−X +Y'].forEach((label, i) => {
            const p = corners[i];
            ctx.fillText(label, p[0]+4, p[1]-4);
          });
        }
      }
    }
  }
  function sync() {
    if (!areas) return;
    const a = areas[selected()];
    [a.center[0]*1000,a.center[1]*1000,a.yaw_deg].forEach((v,i) => coords[i].value = Number(v.toFixed(2)));
    $('#supplyDefault').classList.toggle('hidden',areas.supply.size.every((n,i) => n===defaultSupplySize()[i]));
    draw();
  }
  function close() {
    opening++; frame=null; areas=null; drag=null;
    canvas.classList.add('hidden'); $('#areaTools').classList.add('hidden'); $('#areaEdit').classList.remove('hidden');
  }
  $('#areaEdit').onclick = async () => {
    const id=++opening; $('#areaEdit').disabled=true;
    try {
      const snap=await api('/api/real/workspace/editor'), pic=new Image();
      pic.src=snap.image; await pic.decode();
      if (opening !== id) return;
      frame=snap; areas=structuredClone(snap.areas); image=pic;
      canvas.width=snap.width; canvas.height=snap.height;
      canvas.classList.remove('hidden'); $('#areaTools').classList.remove('hidden'); $('#areaEdit').classList.add('hidden');
      sync();
    } catch(e) { toast(e.message,true); } finally { $('#areaEdit').disabled=false; }
  };
  $('#areaCancel').onclick = close;
  $('#areaSave').onclick = async () => {
    const save=$('#areaSave'); save.disabled=true;
    try {
      if (!areas || coords.some(input => input.value === '' || !input.validity.valid)) return;
      const result=await act('/api/real/workspace',{action:'set',...areas,version:frame.version},'Work areas saved.');
      if (result) {
        close();
        if (result.warnings?.length) toast(result.warnings.join(' · '),true,7000);
      }
    } finally { save.disabled=false; }
  };
  function setAngle(a, value) { a.yaw_deg=((value+180)%360+360)%360-180; }
  coords.forEach((input,i) => {
    input.oninput=() => {
      if (!areas || !Number.isFinite(input.valueAsNumber)) return;
      const a=areas[selected()];
      if (i < 2) a.center[i]=input.valueAsNumber/1000; else setAngle(a,input.valueAsNumber);
      draw();
    };
  });
  for (const [id,d] of [['#areaTurnLeft',-5],['#areaTurnRight',5]]) $(id).onclick=() => {
    const a=areas[selected()]; setAngle(a,a.yaw_deg+d); sync();
  };
  radios.forEach(r => r.onchange=sync);
  $('#areaDefault').onclick=() => { areas=structuredClone(frame.defaults); sync(); };
  $('#supplyDefault').onclick=() => { areas.supply.size=[...defaultSupplySize()]; sync(); };
  function imagePoint(ev) {
    const r=canvas.getBoundingClientRect(), scale=Math.min(r.width/canvas.width,r.height/canvas.height);
    const x=(ev.clientX-r.left-(r.width-scale*canvas.width)/2)/scale;
    const y=(ev.clientY-r.top-(r.height-scale*canvas.height)/2)/scale;
    return x>=0 && y>=0 && x<=canvas.width && y<=canvas.height ? [x,y] : null;
  }
  function inside(area, xy) {
    const a=area.yaw_deg*Math.PI/180, x=xy[0]-area.center[0], y=xy[1]-area.center[1];
    return Math.abs(x*Math.cos(a)+y*Math.sin(a))<=area.size[0]/2 && Math.abs(-x*Math.sin(a)+y*Math.cos(a))<=area.size[1]/2;
  }
  canvas.onpointerdown=ev => {
    if (!frame || drag || ev.button!==0) return;
    const px=imagePoint(ev), xy=px && map(frame.inverse,...px);
    if (!xy) return;
    let name=selected();
    const handle=rotateHandle(areas[name]);
    const turn=handle && Math.hypot(px[0]-handle[0],px[1]-handle[1])<=14;
    if (!turn && !inside(areas[name],xy)) {
      const hit=Object.keys(areas).find(k=>inside(areas[k],xy));
      if (hit) { name=hit; radios.find(r=>r.value===name).checked=true; }
      else areas[name].center=[...xy];
    }
    drag={id:ev.pointerId,name,turn,start:xy,center:[...areas[name].center]};
    canvas.setPointerCapture(ev.pointerId); sync();
  };
  canvas.onpointermove=ev => {
    if (!drag || drag.id!==ev.pointerId) return;
    const px=imagePoint(ev), xy=px && map(frame.inverse,...px);
    if (!xy) return;
    const a=areas[drag.name];
    if (drag.turn) {
      const [dx,dy]=xy.map((v,i)=>v-a.center[i]);
      if (Math.hypot(dx,dy)>0.004) setAngle(a,Math.atan2(dy,dx)*180/Math.PI);
    } else a.center=xy.map((v,i)=>drag.center[i]+v-drag.start[i]);
    sync();
  };
  canvas.onlostpointercapture=() => { drag=null; };
  canvas.onpointerup=ev => { if (canvas.hasPointerCapture(ev.pointerId)) canvas.releasePointerCapture(ev.pointerId); };
  return { close, get active() { return !!frame; } };
}
