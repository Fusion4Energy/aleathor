# SPDX-FileCopyrightText: 2026 F4E
# SPDX-License-Identifier: EUPL-1.2

"""Vanilla-JavaScript Canvas viewport used by the experimental viewer."""

from __future__ import annotations

import panel as pn
import param


class CanvasSliceViewport(pn.reactive.ReactiveHTML):
    """Display immutable rendered frames under a browser-owned viewport."""

    frame = param.Dict(default={})
    canvas_width = param.Integer(default=800, bounds=(1, None))
    canvas_height = param.Integer(default=800, bounds=(1, None))
    initial_bounds = param.List(default=[], item_type=(int, float))
    interaction_mode = param.Selector(default="pan", objects=["pan", "box_zoom"])
    show_grid = param.Boolean(default=True)
    responsive = param.Boolean(default=False)
    command = param.Dict(default={}, instantiate=True)
    navigation = param.Dict(default={
        "schema": "aleathor.canvas-navigation/v1", "id": 0,
        "bounds": [], "width": 0, "height": 0, "operation": "initial",
    }, instantiate=True)
    navigation_events = param.Integer(default=0)
    inspection = param.Dict(default={
        "schema": "aleathor.canvas-inspection/v1", "u": 0.0, "v": 0.0,
        "navigation_id": 0,
    }, instantiate=True)
    inspection_events = param.Integer(default=0)
    timing = param.Dict(default={}, instantiate=True)
    timing_events = param.Integer(default=0)
    selection = param.List(default=[])
    diagnostics = param.Dict(default={}, instantiate=True)
    diagnostic_selection = param.Dict(default={}, instantiate=True)
    diagnostic_selection_events = param.Integer(default=0)
    download_requests = param.Integer(default=0)
    download_name = param.String(default="aleathor-slice.png")

    _template = """
    <div id="viewport" style="position:relative;display:inline-block;max-width:100%;line-height:0;background:#fff">
      <canvas id="canvas" width="${canvas_width}" height="${canvas_height}"
              tabindex="0" aria-label="Aleathor JavaScript slice viewport"
              onpointerdown="${script('pointer_down')}" onpointermove="${script('pointer_move')}"
              onpointerup="${script('pointer_up')}" onpointercancel="${script('pointer_up')}"
              onpointerleave="${script('pointer_leave')}" onwheel="${script('wheel')}"
              style="display:block;max-width:100%;height:auto;background:#fff;cursor:grab;touch-action:none"></canvas>
      <div id="tooltip" role="status" aria-label="Canvas coordinates" style="display:none;position:absolute;pointer-events:none;padding:4px 6px;border:1px solid #777;border-radius:3px;background:#fffffff0;color:#111;font:12px sans-serif;line-height:1.2;white-space:nowrap"></div>
      <div id="busy" style="display:none;position:absolute;top:10px;right:10px;padding:5px 8px;border-radius:4px;background:#202124cc;color:white;font:12px sans-serif;line-height:1.2">Rendering…</div>
    </div>
    """

    _scripts = {
        "after_layout": """
          // Panel runs this after every layout, including control updates.
          // A layout pass must preserve the active gesture and accepted frame.
          if(state.canvas_node===canvas&&!state.disposed){state.draw?.();return}
          state.resize_observer?.disconnect()
          clearTimeout(state.resize_timer);clearTimeout(state.wheel_timer)
          state.canvas_node=canvas
          Object.assign(state, {image:null, frame:null, render_bounds:null, view_bounds:null,
            drag:null, wheel_timer:null, resize_timer:null, resize_observer:null,
            navigation_times:{}, interaction_started:null, geometry_revision:null,
            history:[], history_index:-1, contour_path:null,
            diagnostic_targets:[], disposed:false})

          state.metrics = () => {
            const rect = canvas.getBoundingClientRect()
            const sx = rect.width ? canvas.width / rect.width : 1
            const sy = rect.height ? canvas.height / rect.height : 1
            const horizontal=Math.min(Math.max(0,canvas.width-1),74*sx)
            const vertical=Math.min(Math.max(0,canvas.height-1),60*sy)
            const left=horizontal*58/74,right=horizontal*16/74
            const top=vertical*14/60,bottom=vertical*46/60
            return {rect,sx,sy,left,top,width:Math.max(1,canvas.width-left-right),
                    height:Math.max(1,canvas.height-top-bottom)}
          }
          state.equalize_bounds = (bounds,targetAspect=null) => {
            if(!Array.isArray(bounds)||bounds.length!==4)return bounds
            const values=bounds.map(Number)
            if(!values.every(Number.isFinite))return bounds
            const width=values[1]-values[0],height=values[3]-values[2]
            if(width<=0||height<=0)return bounds
            if(!(Number.isFinite(targetAspect)&&targetAspect>0)){
              const p=state.metrics()
              const cssWidth=p.width/Math.max(Number.EPSILON,p.sx)
              const cssHeight=p.height/Math.max(Number.EPSILON,p.sy)
              targetAspect=cssWidth/cssHeight
            }
            if(!(Number.isFinite(targetAspect)&&targetAspect>0))return [...values]
            const centerU=(values[0]+values[1])/2,centerV=(values[2]+values[3])/2
            let spanU=width,spanV=height
            if(spanU/spanV<targetAspect)spanU=spanV*targetAspect
            else spanV=spanU/targetAspect
            return [centerU-spanU/2,centerU+spanU/2,
                    centerV-spanV/2,centerV+spanV/2]
          }
          state.set_view_bounds = bounds => {
            state.view_bounds=state.equalize_bounds(bounds)
          }
          state.screen_at = (u,v) => {
            const p=state.metrics(), b=state.view_bounds
            return [p.left+(u-b[0])/(b[1]-b[0])*p.width,
                    p.top+(b[3]-v)/(b[3]-b[2])*p.height]
          }
          state.world_at = (event, clamp=false) => {
            if (!state.view_bounds) return null
            const p=state.metrics(); let x=(event.clientX-p.rect.left)*p.sx
            let y=(event.clientY-p.rect.top)*p.sy
            if (!clamp && (x<p.left || x>p.left+p.width || y<p.top || y>p.top+p.height)) return null
            x=Math.max(p.left,Math.min(p.left+p.width,x)); y=Math.max(p.top,Math.min(p.top+p.height,y))
            const b=state.view_bounds
            return [b[0]+(x-p.left)/p.width*(b[1]-b[0]),
                    b[3]-(y-p.top)/p.height*(b[3]-b[2])]
          }
          state.nice_step = span => {
            const rough=Math.abs(span)/6, power=10**Math.floor(Math.log10(rough||1))
            const fraction=rough/power
            return (fraction<=1?1:fraction<=2?2:fraction<=5?5:10)*power
          }
          state.build_contour_path = frame => {
            state.contour_path=null
            const payload=frame?.contours
            if(!payload||payload.schema!=='aleathor.canvas-contours/v1'||!payload.count)return
            const binary=atob(payload.data), bytes=new Uint8Array(binary.length)
            for(let i=0;i<binary.length;i++)bytes[i]=binary.charCodeAt(i)
            const values=new Float32Array(bytes.buffer)
            const path=new Path2D()
            for(let i=0;i<values.length;i+=4){
              path.moveTo(values[i],values[i+1]);path.lineTo(values[i+2],values[i+3])
            }
            state.contour_path=path
          }
          state.draw_diagnostics = context => {
            const d=data.diagnostics||{}, p=state.metrics()
            state.diagnostic_targets=[]
            if(!d.visible||!state.view_bounds)return
            const line=(source,width=2,kind='critical') => {
              const xs=source?.xs||[],ys=source?.ys||[],colors=source?.color||[]
              for(let i=0;i<xs.length;i++){
                const points=xs[i].map((x,j)=>state.screen_at(Number(x),Number(ys[i][j])))
                if(points.length<2)continue
                context.beginPath();context.moveTo(...points[0])
                for(const point of points.slice(1))context.lineTo(...point)
                context.strokeStyle=colors[i]||'#d32f2f';context.lineWidth=width*p.sx
                context.setLineDash([2*p.sx,4*p.sx]);context.lineCap='round';context.stroke()
                if(kind){state.diagnostic_targets.push({type:'line',points,
                  source:kind,index:Number((kind==='critical'?source.finding_index:source.component_index)?.[i]??-1),
                  scope:source.scope?.[i]||'',label:source.label?.[i]||'Geometry finding'})}
              }
            }
            const markers=(source,kind) => {
              const values=source?.x||[]
              for(let i=0;i<values.length;i++){
                const point=state.screen_at(Number(values[i]),Number(source.y[i]))
                const index=Number((kind==='critical'?source.finding_index:source.component_index)?.[i]??-1)
                const selected=(kind==='critical'&&index===Number(d.selected_critical_index))||
                  (kind==='coverage'&&index===Number(d.selected_component_index))
                const size=(kind==='critical'?7:6)*p.sx+(selected?2*p.sx:0)
                context.beginPath();const shape=source.marker?.[i]||'circle'
                if(shape==='diamond'){context.moveTo(point[0],point[1]-size);context.lineTo(point[0]+size,point[1]);context.lineTo(point[0],point[1]+size);context.lineTo(point[0]-size,point[1]);context.closePath()}
                else if(shape==='triangle'){context.moveTo(point[0],point[1]-size);context.lineTo(point[0]+size,point[1]+size);context.lineTo(point[0]-size,point[1]+size);context.closePath()}
                else if(shape==='x'){context.moveTo(point[0]-size,point[1]-size);context.lineTo(point[0]+size,point[1]+size);context.moveTo(point[0]+size,point[1]-size);context.lineTo(point[0]-size,point[1]+size)}
                else context.arc(point[0],point[1],size,0,2*Math.PI)
                context.fillStyle=source.color?.[i]||'#d32f2f';context.strokeStyle='#fff';context.lineWidth=(selected?3:1.5)*p.sx
                if(shape!=='x')context.fill();context.stroke()
                state.diagnostic_targets.push({type:'point',point,radius:Math.max(9*p.sx,size+3*p.sx),
                  source:kind,index,
                  scope:source.scope?.[i]||'',label:source.label?.[i]||'Geometry finding'})
              }
            }
            const rectangles=(source,coverage=false) => {
              const left=source?.left||[]
              for(let i=0;i<left.length;i++){
                const a=state.screen_at(Number(left[i]),Number(source.top[i]))
                const z=state.screen_at(Number(source.right[i]),Number(source.bottom[i]))
                context.fillStyle=coverage?(source.color?.[i]||'#607d8b'):'#78909c'
                context.globalAlpha=coverage?Number(source.alpha?.[i]??.1):.1
                context.fillRect(a[0],a[1],z[0]-a[0],z[1]-a[1]);context.globalAlpha=1
                context.strokeStyle=coverage?(source.color?.[i]||'#607d8b'):'#546e7a'
                context.lineWidth=p.sx;context.setLineDash([4*p.sx,3*p.sx])
                context.strokeRect(a[0],a[1],z[0]-a[0],z[1]-a[1])
              }
            }
            context.save();context.beginPath();context.rect(p.left,p.top,p.width,p.height);context.clip()
            if(d.show_unchecked)rectangles(d.unchecked)
            if(d.advanced){rectangles(d.coverage,true);line(d.sampled_boundaries,1.7,'coverage')}
            line(d.analytic_boundaries,2.4,'critical');markers(d.markers,'coverage');markers(d.critical_markers,'critical')
            line(d.selected?.boundary,3.6,null)
            if(d.advanced){
              rectangles(d.selected?.tile,true);rectangles(d.component_outline,true)
              for(const name of ['probe','direction']){const source=d.selected?.[name]||{}
                for(let i=0;i<(source.x0||[]).length;i++){const a=state.screen_at(source.x0[i],source.y0[i]),z=state.screen_at(source.x1[i],source.y1[i])
                  context.beginPath();context.moveTo(...a);context.lineTo(...z);context.strokeStyle=name==='probe'?'#fff':'#fb8c00'
                  context.lineWidth=(name==='probe'?3:2)*p.sx;context.setLineDash(name==='direction'?[2*p.sx,4*p.sx]:[]);context.stroke()}}
              for(const name of ['probe_points','witness']){const source=d.selected?.[name]||{}
                for(let i=0;i<(source.x||[]).length;i++){const point=state.screen_at(source.x[i],source.y[i]);context.beginPath()
                  context.arc(...point,(name==='witness'?8:5)*p.sx,0,2*Math.PI);context.fillStyle=source.color?.[i]||'#fb8c00';context.fill()
                  context.strokeStyle='#fff';context.lineWidth=1.5*p.sx;context.stroke()}}
            }
            context.restore();context.setLineDash([]);context.globalAlpha=1
          }
          state.diagnostic_hit = event => {
            if(!(data.diagnostics||{}).visible)return null
            const p=state.metrics(),x=(event.clientX-p.rect.left)*p.sx,y=(event.clientY-p.rect.top)*p.sy
            const distance=(x0,y0,x1,y1)=>{const dx=x1-x0,dy=y1-y0,l=dx*dx+dy*dy
              const t=l?Math.max(0,Math.min(1,((x-x0)*dx+(y-y0)*dy)/l)):0
              return Math.hypot(x-(x0+t*dx),y-(y0+t*dy))}
            for(let i=state.diagnostic_targets.length-1;i>=0;i--){const target=state.diagnostic_targets[i]
              if(target.index<0)continue
              if(target.type==='point'&&Math.hypot(x-target.point[0],y-target.point[1])<=target.radius)return target
              if(target.type==='line')for(let j=1;j<target.points.length;j++)if(distance(...target.points[j-1],...target.points[j])<=7*p.sx)return target}
            return null
          }
          state.draw_axes = context => {
            const b=state.view_bounds; if (!b) return
            const p=state.metrics(), xs=state.nice_step(b[1]-b[0]), ys=state.nice_step(b[3]-b[2])
            const font=Math.max(10,Math.min(14,11*p.sx)); context.save()
            context.font=`${font}px sans-serif`; context.lineWidth=Math.max(1,p.sx)
            context.strokeStyle='#00000026'; context.fillStyle='#222'
            if (data.show_grid) {
              context.textBaseline='top'; context.textAlign='center'
              for(let v=Math.ceil(b[0]/xs)*xs;v<=b[1]+xs*1e-9;v+=xs){
                const x=state.screen_at(v,b[2])[0]; context.beginPath();context.moveTo(x,p.top)
                context.lineTo(x,p.top+p.height);context.stroke()
                context.fillText(Number(v.toPrecision(7)).toString(),x,p.top+p.height+5*p.sy)}
              context.textAlign='right';context.textBaseline='middle'
              for(let v=Math.ceil(b[2]/ys)*ys;v<=b[3]+ys*1e-9;v+=ys){
                const y=state.screen_at(b[0],v)[1];context.beginPath();context.moveTo(p.left,y)
                context.lineTo(p.left+p.width,y);context.stroke()
                context.fillText(Number(v.toPrecision(7)).toString(),p.left-5*p.sx,y)}
            }
            context.strokeStyle='#444';context.strokeRect(p.left,p.top,p.width,p.height)
            const labels=state.frame?.axis_labels||['U','V'];context.font=`bold ${font}px sans-serif`
            context.textAlign='center';context.textBaseline='bottom'
            context.fillText(labels[0],p.left+p.width/2,canvas.height)
            context.save();context.translate(font,p.top+p.height/2);context.rotate(-Math.PI/2)
            context.fillText(labels[1],0,0);context.restore();context.restore()
          }
          state.draw = () => {
            const c=canvas.getContext('2d'), p=state.metrics(), b=state.view_bounds
            c.clearRect(0,0,canvas.width,canvas.height);c.fillStyle='#fff';c.fillRect(0,0,canvas.width,canvas.height)
            if(state.image&&b&&state.render_bounds){
              const r=state.render_bounds, bw=b[1]-b[0], bh=b[3]-b[2]
              const x=p.left+(r[0]-b[0])/bw*p.width, y=p.top+(b[3]-r[3])/bh*p.height
              const w=(r[1]-r[0])/bw*p.width, h=(r[3]-r[2])/bh*p.height
              c.save();c.beginPath();c.rect(p.left,p.top,p.width,p.height);c.clip()
              c.imageSmoothingEnabled=false;c.drawImage(state.image,x,y,w,h)
              if(state.contour_path){
                c.save();c.translate(x,y);c.scale(w/state.frame.width,h/state.frame.height)
                c.strokeStyle='#111';c.lineCap='square'
                c.lineWidth=1.25*Math.abs(state.frame.width/w);c.stroke(state.contour_path);c.restore()
              }
              c.font=`${state.frame?.label_font_size||10}px sans-serif`;c.textAlign='center';c.textBaseline='middle'
              for(const label of state.labels||[]){const point=state.screen_at(label.x,label.y)
                if(label.leader){const anchor=state.screen_at(label.anchor_x,label.anchor_y)
                  c.beginPath();c.moveTo(...anchor);c.lineTo(...point);c.lineWidth=1;c.strokeStyle='#222';c.stroke()}
                c.lineWidth=3;c.strokeStyle='rgba(255,255,255,.9)';c.strokeText(label.text,...point)
                c.fillStyle='#111';c.fillText(label.text,...point)}c.restore()}
            state.draw_axes(c)
            state.draw_diagnostics(c)
            if(b&&data.selection.length===2){const point=state.screen_at(...data.selection)
              c.beginPath();c.arc(...point,6*p.sx,0,2*Math.PI);c.fillStyle='#fff';c.fill()
              c.lineWidth=3*p.sx;c.strokeStyle='#d32f2f';c.stroke()}
            if(state.drag?.mode==='box_zoom'&&state.drag.current){const a=state.screen_at(...state.drag.start)
              const z=state.screen_at(...state.drag.current);c.fillStyle='#1976d233';c.strokeStyle='#1976d2'
              c.lineWidth=Math.max(1,p.sx);c.fillRect(a[0],a[1],z[0]-a[0],z[1]-a[1])
              c.strokeRect(a[0],a[1],z[0]-a[0],z[1]-a[1])}
          }
          state.record_history = bounds => {
            const current=state.history[state.history_index]
            if(current&&current.every((v,i)=>Math.abs(v-bounds[i])<1e-12))return
            state.history=state.history.slice(0,state.history_index+1)
            state.history.push([...bounds]);state.history_index=state.history.length-1
          }
          state.publish_navigation = (operation='navigation',record=true) => {
            if(!state.view_bounds||state.disposed)return
            if(record)state.record_history(state.view_bounds)
            const plot=state.metrics()
            if(operation==='resize'){
              const size=[Math.max(1,Math.round(plot.width)),Math.max(1,Math.round(plot.height))]
              if(state.last_resize_size&&size.every((value,index)=>value===state.last_resize_size[index]))return
              state.last_resize_size=size
            }
            const id=(data.navigation.id||0)+1
            state.navigation_times={[id]:Number.isFinite(state.interaction_started)?state.interaction_started:performance.now()}
            state.interaction_started=null;data.navigation={schema:'aleathor.canvas-navigation/v1',id,
              bounds:[...state.view_bounds],width:Math.max(1,Math.round(plot.width)),
              height:Math.max(1,Math.round(plot.height)),operation}
            data.navigation_events+=1;busy.style.display='block'
          }
          state.load_frame = () => {
            const frame=data.frame;if(!frame||frame.schema!=='aleathor.canvas-frame/v1')return
            if(frame.navigation_id<(data.navigation.id||0))return
            if(state.geometry_revision!=null&&frame.geometry_revision<state.geometry_revision)return
            const received=performance.now(), image=new Image()
            image.onload=()=>{if(state.disposed||data.frame.request_id!==frame.request_id||frame.navigation_id<(data.navigation.id||0))return
              state.image=image;state.frame=frame;state.geometry_revision=frame.geometry_revision
              state.build_contour_path(frame)
              state.render_bounds=[...frame.bounds];state.labels=frame.labels||[]
              if(!state.view_bounds||frame.navigation_id===data.navigation.id)state.set_view_bounds(frame.bounds)
              if(!state.history.length)state.record_history(state.view_bounds)
              busy.style.display=frame.navigation_id===data.navigation.id?'none':'block';state.draw()
              requestAnimationFrame(()=>requestAnimationFrame(()=>{const painted=performance.now()
                const started=state.navigation_times[frame.navigation_id];data.timing={schema:'aleathor.canvas-timing/v1',
                  request_id:frame.request_id,navigation_id:frame.navigation_id,operation:frame.operation,
                  paint_ms:painted-received,interaction_ms:Number.isFinite(started)?painted-started:null}
                delete state.navigation_times[frame.navigation_id];data.timing_events+=1}))}
            image.src=frame.image
          }
          state.pointer_down = event => {if(event.button!==0)return;const point=state.world_at(event);if(!point)return
            canvas.setPointerCapture(event.pointerId);const mode=event.shiftKey?'box_zoom':data.interaction_mode
            state.drag={pointer:event.pointerId,x:event.clientX,y:event.clientY,moved:false,
              bounds:[...state.view_bounds],start:point,current:point,mode};state.interaction_started=performance.now()
            canvas.style.cursor=mode==='pan'?'grabbing':'crosshair'}
          state.pointer_move = event => {const point=state.world_at(event,Boolean(state.drag))
            if(point&&!state.drag){const labels=state.frame?.axis_labels||['U','V'],hit=state.diagnostic_hit(event)
              tooltip.textContent=hit?hit.label:`${labels[0]} ${point[0].toPrecision(7)}, ${labels[1]} ${point[1].toPrecision(7)}`
              const p=state.metrics();tooltip.style.left=`${event.clientX-p.rect.left+12}px`
              tooltip.style.top=`${event.clientY-p.rect.top+12}px`;tooltip.style.display='block';canvas.style.cursor=hit?'pointer':(data.interaction_mode==='pan'?'grab':'crosshair')}
            const d=state.drag;if(!d||d.pointer!==event.pointerId||!point)return;tooltip.style.display='none'
            const dx=event.clientX-d.x,dy=event.clientY-d.y;d.moved||=Math.abs(dx)+Math.abs(dy)>3;d.current=point
            if(d.mode==='pan'){const p=state.metrics(),w=d.bounds[1]-d.bounds[0],h=d.bounds[3]-d.bounds[2]
              const du=-dx*p.sx/p.width*w,dv=dy*p.sy/p.height*h
              state.view_bounds=[d.bounds[0]+du,d.bounds[1]+du,d.bounds[2]+dv,d.bounds[3]+dv]}state.draw()}
          state.pointer_up = event => {const d=state.drag;if(!d||d.pointer!==event.pointerId)return
            canvas.releasePointerCapture(event.pointerId);state.drag=null
            canvas.style.cursor=data.interaction_mode==='pan'?'grab':'crosshair'
            if(d.moved&&d.mode==='box_zoom'){const end=d.current
              if(Math.abs(end[0]-d.start[0])>1e-12&&Math.abs(end[1]-d.start[1])>1e-12)
                state.set_view_bounds([Math.min(d.start[0],end[0]),Math.max(d.start[0],end[0]),
                  Math.min(d.start[1],end[1]),Math.max(d.start[1],end[1])])}
            state.draw();if(d.moved)state.publish_navigation(d.mode);else{const hit=state.diagnostic_hit(event)
              if(hit){data.diagnostic_selection={schema:'aleathor.canvas-diagnostic-selection/v1',source:hit.source,
                index:hit.index,scope:hit.scope||''};data.diagnostic_selection_events+=1;return}
              const point=state.world_at(event);if(!point)return;data.inspection={schema:'aleathor.canvas-inspection/v1',u:point[0],v:point[1],
                navigation_id:data.navigation.id||0};data.inspection_events+=1}}
          state.wheel = event => {const center=state.world_at(event);if(!center)return;event.preventDefault()
            if(state.wheel_timer==null)state.interaction_started=performance.now()
            const factor=Math.exp(Math.max(-1.5,Math.min(1.5,event.deltaY*.001))),b=state.view_bounds
            state.view_bounds=[center[0]+(b[0]-center[0])*factor,center[0]+(b[1]-center[0])*factor,
              center[1]+(b[2]-center[1])*factor,center[1]+(b[3]-center[1])*factor]
            state.draw();clearTimeout(state.wheel_timer);state.wheel_timer=setTimeout(()=>{
              state.wheel_timer=null;state.publish_navigation('wheel_zoom')},120)}
          state.run_command = () => {const action=data.command?.action
            if(action==='back'&&state.history_index>0){state.history_index-=1
              state.view_bounds=[...state.history[state.history_index]];state.draw();state.publish_navigation('history_back',false)}
            else if(action==='forward'&&state.history_index+1<state.history.length){state.history_index+=1
              state.view_bounds=[...state.history[state.history_index]];state.draw();state.publish_navigation('history_forward',false)}
            else if(action==='fullscreen'){if(document.fullscreenElement===viewport)document.exitFullscreen()
              else if(viewport.requestFullscreen)viewport.requestFullscreen()}
            else if(action==='set_bounds'&&Array.isArray(data.command.bounds)&&data.command.bounds.length===4){
              state.set_view_bounds(data.command.bounds);state.draw();state.publish_navigation('focus')}}
          state.configure_dimensions = () => {if(data.responsive)return
            canvas.width=data.canvas_width;canvas.height=data.canvas_height
            canvas.style.width='';canvas.style.height='auto'
            if(state.view_bounds)state.set_view_bounds(state.view_bounds)
            state.draw?.()}
          state.configure_resize = () => {state.resize_observer?.disconnect();state.resize_observer=null
            state.last_resize_size=null
            viewport.style.width=data.responsive?'100%':'auto'
            state.configure_dimensions();if(!data.responsive||!globalThis.ResizeObserver)return
            const sourceWidth=state.frame?.width||Math.max(1,data.canvas_width-74)
            const sourceHeight=state.frame?.height||Math.max(1,data.canvas_height-60)
            const aspect=sourceWidth/sourceHeight
            state.resize_observer=new ResizeObserver(entries=>{const cssWidth=Math.max(1,entries[0].contentRect.width)
              const cssHeight=Math.max(1,Math.max(1,cssWidth-74)/aspect+60)
              const ratio=Math.max(1,window.devicePixelRatio||1)
              const width=Math.min(8192,Math.round(cssWidth*ratio)),height=Math.min(8192,Math.round(cssHeight*ratio))
              canvas.style.width=`${cssWidth}px`;canvas.style.height=`${cssHeight}px`
              if(Math.abs(canvas.width-width)<2&&Math.abs(canvas.height-height)<2)return
              canvas.width=width;canvas.height=height
              if(state.view_bounds)state.set_view_bounds(state.view_bounds)
              state.draw();clearTimeout(state.resize_timer)
              state.resize_timer=setTimeout(()=>state.publish_navigation('resize',false),250)})
            state.resize_observer.observe(viewport)}
          state.load_frame();state.configure_resize()
        """,
        "pointer_down": "state.pointer_down?.(event)",
        "pointer_move": "state.pointer_move?.(event)",
        "pointer_up": "state.pointer_up?.(event)",
        "pointer_leave": "if (!state.drag) tooltip.style.display = 'none'",
        "diagnostics": "state.draw?.()",
        "wheel": "state.wheel?.(event)",
        "frame": "state.load_frame?.()",
        "selection": "state.draw?.()",
        "show_grid": "state.draw?.()",
        "interaction_mode": "canvas.style.cursor = data.interaction_mode === 'pan' ? 'grab' : 'crosshair'",
        "responsive": "state.configure_resize?.()",
        "canvas_width": "state.configure_dimensions?.()",
        "canvas_height": "state.configure_dimensions?.()",
        "command": "state.run_command?.()",
        "download_requests": """
          canvas.toBlob(blob=>{if(!blob)return;const link=document.createElement('a')
            link.href=URL.createObjectURL(blob);link.download=data.download_name||'aleathor-slice.png'
            link.click();setTimeout(()=>URL.revokeObjectURL(link.href),0)},'image/png')
        """,
        "remove": """
          state.disposed=true;clearTimeout(state.wheel_timer);clearTimeout(state.resize_timer)
          state.resize_observer?.disconnect()
        """,
    }
