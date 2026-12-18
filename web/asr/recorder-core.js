/*
Audio Recording
https://github.com/xiangyuecn/Recorder
*/
(function(factory){
	factory(window);
	//umd returnExports.js
	if(typeof(define)=='function' && define.amd){
		define(function(){
			return Recorder;
		});
	};
	if(typeof(module)=='object' && module.exports){
		module.exports=Recorder;
	};
}(function(window){
"use strict";

var NOOP=function(){};

var Recorder=function(set){
	return new initFn(set);
};
Recorder.LM="2023-02-01 18:05";
var RecTxt="Recorder";
var getUserMediaTxt="getUserMedia";
var srcSampleRateTxt="srcSampleRate";
var sampleRateTxt="sampleRate";
var CatchTxt="catch";


// Whether global microphone recording is already open and ready to receive audio data
Recorder.IsOpen=function(){
	var stream=Recorder.Stream;
	if(stream){
		var tracks=stream.getTracks&&stream.getTracks()||stream.audioTracks||[];
		var track=tracks[0];
		if(track){
			var state=track.readyState;
			return state=="live"||state==track.LIVE;
		};
	};
	return false;
};
/*AudioContext buffer size for H5 recording. Affects onProcess callback rate: at AudioContext.sampleRate=48000, 4096 is ~12 frames/s; tuning this yields smoother callback animations.
	Allowed values: 256, 512, 1024, 2048, 4096, 8192, or 16384
	Note: do not set too low; at 2048 or below some browsers may not keep up, causing audio quality issues.
	Usually no adjustment is needed; after changing it, close any open recording and open again for it to take effect.
*/
Recorder.BufferSize=4096;
// Destroy all held global resources; call this explicitly when completely removing Recorder
Recorder.Destroy=function(){
	CLog(RecTxt+" Destroy");
	Disconnect();// Disconnect any existing global Stream and resources
	
	for(var k in DestroyList){
		DestroyList[k]();
	};
};
var DestroyList={};
// Register a handler for destroying global resources
Recorder.BindDestroy=function(key,call){
	DestroyList[key]=call;
};
// Check whether the browser supports recording; can be called anytime. Note: only checks browser capability, does not prompt for user permission or check specific format support.
Recorder.Support=function(){
	var scope=navigator.mediaDevices||{};
	if(!scope[getUserMediaTxt]){
		scope=navigator;
		scope[getUserMediaTxt]||(scope[getUserMediaTxt]=scope.webkitGetUserMedia||scope.mozGetUserMedia||scope.msGetUserMedia);
	};
	if(!scope[getUserMediaTxt]){
		return false;
	};
	Recorder.Scope=scope;
	
	if(!Recorder.GetContext()){
		return false;
	};
	return true;
};
// Get the global AudioContext object, or null if unsupported by the browser
Recorder.GetContext=function(){
	var AC=window.AudioContext;
	if(!AC){
		AC=window.webkitAudioContext;
	};
	if(!AC){
		return null;
	};
	
	if(!Recorder.Ctx||Recorder.Ctx.state=="closed"){
		// Cannot recreate repeatedly; older browsers hit "number of hardware contexts reached maximum (6)"
		Recorder.Ctx=new AC();
		
		Recorder.BindDestroy("Ctx",function(){
			var ctx=Recorder.Ctx;
			if(ctx&&ctx.close){// Close if supported, otherwise keep
				ctx.close();
				Recorder.Ctx=0;
			};
		});
	};
	return Recorder.Ctx;
};


/*Whether to enable MediaRecorder.WebM.PCM for audio capture (if supported by the browser). Enabled by default; falls back to AudioWorklet or ScriptProcessor when disabled or unsupported. MediaRecorder captures better audio with virtually no dropped frames, so keeping it enabled is recommended.*/
var ConnectEnableWebM="ConnectEnableWebM";
Recorder[ConnectEnableWebM]=true;

/*Whether to enable AudioWorklet for audio capture (if supported by the browser). Disabled by default; falls back to legacy ScriptProcessor when disabled or unsupported. AudioWorklet is currently less stable than ScriptProcessor on mobile. Ignored when ConnectEnableWebM is enabled and active.*/
var ConnectEnableWorklet="ConnectEnableWorklet";
Recorder[ConnectEnableWorklet]=false;

/*Initialize H5 audio capture connection. If sourceStream is provided, performs a simple one-time connection. For regular microphone recording, the Stream is global: on Safari, disconnecting prevents reconnecting (resulting in silence), so global handling avoids disconnect and abstracts low-level details for better compatibility and reliability.*/
var Connect=function(streamStore,isUserMedia){
	var bufferSize=streamStore.BufferSize||Recorder.BufferSize;
	
	var ctx=Recorder.Ctx,stream=streamStore.Stream;
	var mediaConn=function(node){
		var media=stream._m=ctx.createMediaStreamSource(stream);
		var ctxDest=ctx.destination,cmsdTxt="createMediaStreamDestination";
		if(ctx[cmsdTxt]){
			ctxDest=ctx[cmsdTxt]();
		};
		media.connect(node);
		node.connect(ctxDest);
	}
	var isWebM,isWorklet,badInt,webMTips="";
	var calls=stream._call;
	
	// Process audio data returned from browser
	var onReceive=function(float32Arr){
		for(var k0 in calls){//has item
			var size=float32Arr.length;
			
			var pcm=new Int16Array(size);
			var sum=0;
			for(var j=0;j<size;j++){//floatTo16BitPCM 
				var s=Math.max(-1,Math.min(1,float32Arr[j]));
				s=s<0?s*0x8000:s*0x7FFF;
				pcm[j]=s;
				sum+=Math.abs(s);
			};
			
			for(var k in calls){
				calls[k](pcm,sum);
			};
			
			return;
		};
	};
	
	var scriptProcessor="ScriptProcessor";// String constants to aid JS minification
	var audioWorklet="audioWorklet";
	var recAudioWorklet=RecTxt+" "+audioWorklet;
	var RecProc="RecProc";
	var MediaRecorderTxt="MediaRecorder";
	var MRWebMPCM=MediaRecorderTxt+".WebM.PCM";


//===================Connection Method 3=========================
	// Legacy ScriptProcessor handling: compatible with all browsers; deprecated but more robust and faster than AudioWorklet on mobile
	var oldFn=ctx.createScriptProcessor||ctx.createJavaScriptNode;
	var oldIsBest=". Because "+audioWorklet+" fires 375 callbacks/sec internally, mobile devices may suffer performance issues and dropped callbacks causing shortened recordings; PC is unaffected. Enabling "+audioWorklet+" is not recommended for now.";
	var oldScript=function(){
		isWorklet=stream.isWorklet=false;
		_Disconn_n(stream);
		CLog("Connect uses legacy "+scriptProcessor+", "+(Recorder[ConnectEnableWorklet]?"already":"can")+" set "+RecTxt+"."+ConnectEnableWorklet+"=true to try "+audioWorklet+webMTips+oldIsBest,3);
		
		var process=stream._p=oldFn.call(ctx,bufferSize,1,1);// Mono channel to simplify data processing
		mediaConn(process);
		
		var _DsetTxt="_D220626",_Dset=Recorder[_DsetTxt];if(_Dset)CLog("Use "+RecTxt+"."+_DsetTxt,3);
		process.onaudioprocess=function(e){
			var arr=e.inputBuffer.getChannelData(0);
			if(_Dset){// Temporary debug parameter, will be removed in the future
				arr=new Float32Array(arr);// Buffer is shared, must copy
				setTimeout(function(){ onReceive(arr) });// Exit callback immediately to minimize impact on browser recording
			}else{
				onReceive(arr);
			};
		};
	};


//===================Connection Method 2=========================
var connWorklet=function(){
	// Try enabling AudioWorklet processing
	isWebM=stream.isWebM=false;
	_Disconn_r(stream);
	
	isWorklet=stream.isWorklet=!oldFn || Recorder[ConnectEnableWorklet];
	var AwNode=window.AudioWorkletNode;
	if(!(isWorklet && ctx[audioWorklet] && AwNode)){
		oldScript();// Disabled or unsupported, fall back to legacy ScriptProcessor
		return;
	};
	var clazzUrl=function(){
		var xf=function(f){return f.toString().replace(/^function|DEL_/g,"").replace(/\$RA/g,recAudioWorklet)};
		var clazz='class '+RecProc+' extends AudioWorkletProcessor{';
			clazz+="constructor "+xf(function(option){
				DEL_super(option);
				var This=this,bufferSize=option.processorOptions.bufferSize;
				This.bufferSize=bufferSize;
				This.buffer=new Float32Array(bufferSize*2);// Invalid size corrupting buffer is ignored
				This.pos=0;
				This.port.onmessage=function(e){
					if(e.data.kill){
						This.kill=true;
						console.log("$RA kill call");
					}
				};
				console.log("$RA .ctor call", option);
			});
			
			// https://developer.mozilla.org/en-US/docs/Web/API/AudioWorkletProcessor/process 128 samples per callback (375/sec); high frequency causes mobile performance issues and dropped data, PC appears unaffected
			clazz+="process "+xf(function(input,b,c){// Callbacks begin only after ctx is active
				var This=this,bufferSize=This.bufferSize;
				var buffer=This.buffer,pos=This.pos;
				input=(input[0]||[])[0]||[];
				if(input.length){
					buffer.set(input,pos);
					pos+=input.length;
					
					var len=~~(pos/bufferSize)*bufferSize;
					if(len){
						this.port.postMessage({ val: buffer.slice(0,len) });
						
						var more=buffer.subarray(len,pos);
						buffer=new Float32Array(bufferSize*2);
						buffer.set(more);
						pos=more.length;
						This.buffer=buffer;
					}
					This.pos=pos;
				}
				return !This.kill;
			});
		clazz+='}'
			+'try{'
				+'registerProcessor("'+RecProc+'", '+RecProc+')'
			+'}catch(e){'
				+'console.error("'+recAudioWorklet+' registration failed",e)'
			+'}';
		// Some browsers throw "Not allowed to load local resource" for URL.createObjectURL locally; use data URL directly
		return "data:text/javascript;base64,"+btoa(unescape(encodeURIComponent(clazz)));
	};
	
	var awNext=function(){// Can continue, disconnect has not been called
		return isWorklet && stream._na;
	};
	var nodeAlive=stream._na=function(){
		// Called on start: if no data arrives, assume AudioWorklet failed and fall back to legacy
		if(badInt!==""){// No data callback received yet
			clearTimeout(badInt);
			badInt=setTimeout(function(){
				badInt=0;
				if(awNext()){
					CLog(audioWorklet+" returned no audio, falling back to "+scriptProcessor,3);
					oldFn&&oldScript();// If legacy is gone in the future, this might be a false positive
				};
			},500);
		};
	};
	var createNode=function(){
		if(!awNext())return;
		var node=stream._n=new AwNode(ctx, RecProc, {
			processorOptions:{bufferSize:bufferSize}
		});
		mediaConn(node);
		node.port.onmessage=function(e){
			if(badInt){
				clearTimeout(badInt);badInt="";
			};
			if(awNext()){
				onReceive(e.data.val);
			}else if(!isWorklet){
				CLog(audioWorklet+" extra callback",3);
			};
		};
		CLog("Connect uses "+audioWorklet+", set "+RecTxt+"."+ConnectEnableWorklet+"=false to restore legacy "+scriptProcessor+webMTips+oldIsBest,3);
	};
	
	// Running ctx.resume() on start concurrently with node creation crashes some browsers (see ztest_chrome_bug_AudioWorkletNode.html). Wrap all code inside resume().finally() to avoid this.
	ctx.resume()[calls&&"finally"](function(){// Comment out this line to observe browser crash STATUS_ACCESS_VIOLATION
		if(!awNext())return;
		if(ctx[RecProc]){
			createNode();
			return;
		};
		var url=clazzUrl();
		ctx[audioWorklet].addModule(url).then(function(e){
			if(!awNext())return;
			ctx[RecProc]=1;
			createNode();
			if(badInt){// Restart timer
				nodeAlive();
			};
		})[CatchTxt](function(e){ // Keyword workaround to keep "catch" as string during minification
			CLog(audioWorklet+".addModule failed",1,e);
			awNext()&&oldScript();
		});
	});
};


//===================Connection Method 1=========================
var connWebM=function(){
	// Try enabling MediaRecorder webm+pcm capture
	var MR=window[MediaRecorderTxt];
	var onData="ondataavailable";
	var webmType="audio/webm; codecs=pcm";
	isWebM=stream.isWebM=Recorder[ConnectEnableWebM];
	
	var supportMR=MR && (onData in MR.prototype) && MR.isTypeSupported(webmType);
	webMTips=supportMR?"":" (This browser does not support "+MRWebMPCM+")";
	if(!isUserMedia || !isWebM || !supportMR){
		connWorklet(); // Non-microphone stream (MediaRecorder sample rate uncontrollable), disabled, or unsupported
		return;
	}
	
	var mrNext=function(){// Can continue, disconnect has not been called
		return isWebM && stream._ra;
	};
	var mrAlive=stream._ra=function(){
		// Called on start: if no data arrives, assume MediaRecorder failed and downgrade
		if(badInt!==""){// No data callback received yet
			clearTimeout(badInt);
			badInt=setTimeout(function(){
				// badInt=0; keep for nodeAlive to continue checking
				if(mrNext()){
					CLog(MediaRecorderTxt+" returned no audio, downgrading to "+audioWorklet,3);
					connWorklet();
				};
			},500);
		};
	};
	
	var mrSet=Object.assign({mimeType:webmType}, Recorder.ConnectWebMOptions);
	var mr=stream._r=new MR(stream, mrSet);
	var webmData=stream._rd={sampleRate:ctx[sampleRateTxt]};
	mr[onData]=function(e){
		// Extract PCM from WebM; if extraction fails, wait for badInt timeout to downgrade
		var reader=new FileReader();
		reader.onloadend=function(){
			if(mrNext()){
				var f32arr=WebM_Extract(new Uint8Array(reader.result),webmData);
				if(!f32arr)return;
				if(f32arr==-1){// Cannot extract, downgrade immediately
					connWorklet();
					return;
				};
				
				if(badInt){
					clearTimeout(badInt);badInt="";
				};
				onReceive(f32arr);
			}else if(!isWebM){
				CLog(MediaRecorderTxt+" extra callback",3);
			};
		};
		reader.readAsArrayBuffer(e.data);
	};
	mr.start(~~(bufferSize/48));// Callback interval based on 48kHz
	CLog("Connect uses "+MRWebMPCM+", set "+RecTxt+"."+ConnectEnableWebM+"=false to restore "+audioWorklet+" or legacy "+scriptProcessor);
};

	connWebM();
};
var ConnAlive=function(stream){
	if(stream._na) stream._na(); // Check whether AudioWorklet connection is alive; roll back to legacy ScriptProcessor if not
	if(stream._ra) stream._ra(); // Check whether MediaRecorder connection is alive; downgrade if not
};
var _Disconn_n=function(stream){
	stream._na=null;
	if(stream._n){
		stream._n.port.postMessage({kill:true});
		stream._n.disconnect();
		stream._n=null;
	};
};
var _Disconn_r=function(stream){
	stream._ra=null;
	if(stream._r){
		stream._r.stop();
		stream._r=null;
	};
};
var Disconnect=function(streamStore){
	streamStore=streamStore||Recorder;
	var isGlobal=streamStore==Recorder;
	
	var stream=streamStore.Stream;
	if(stream){
		if(stream._m){
			stream._m.disconnect();
			stream._m=null;
		};
		if(stream._p){
			stream._p.disconnect();
			stream._p.onaudioprocess=stream._p=null;
		};
		_Disconn_n(stream);
		_Disconn_r(stream);
		
		if(isGlobal){// When global, stop the microphone stream; do not touch directly provided streams
			var tracks=stream.getTracks&&stream.getTracks()||stream.audioTracks||[];
			for(var i=0;i<tracks.length;i++){
				var track=tracks[i];
				track.stop&&track.stop();
			};
			stream.stop&&stream.stop();
		};
	};
	streamStore.Stream=0;
};

/*Convert sample rate of PCM data
pcmDatas: [[Int16,...]] List of PCM chunks
pcmSampleRate:48000 Source PCM sample rate
newSampleRate:16000 Target sample rate; no-op if newSampleRate>=pcmSampleRate, resamples if lower
prevChunkInfo:{} Optional return value from previous call for continuous conversion; starts where the previous call ended, or pass a custom ChunkInfo to start from a specific offset
option:{ Optional configuration
		frameSize:123456 Frame size (number of Int16 samples per frame); output length is a multiple of frameSize for continuous conversion. Currently useful for mp3 (1152) so encoded duration matches PCM exactly without padding the last frame.
		frameType:"" Frame type (usually rec.set.type); automatically sets optimal frameSize (mp3=1152, others=1).
			At most one of these two may be used for continuous conversion, and prevChunkInfo must also be provided. Omit on the final chunk to flush remaining samples.
	}

Returns ChunkInfo:{
	// Configurable to start conversion from a given position to the end
	index:0 Index processed up to in pcmDatas
	offset:0.0 Next offset within the PCM chunk at index
	
	// Return-only fields
	frameNext:null||[Int16,...] Partial samples for the next frame (when frameSize is set)
	sampleRate:16000 Resulting sample rate (<=newSampleRate)
	data:[Int16,...] Resampled PCM output; length may be 0 if no new data in continuous mode
}
*/
Recorder.SampleData=function(pcmDatas,pcmSampleRate,newSampleRate,prevChunkInfo,option){
	prevChunkInfo||(prevChunkInfo={});
	var index=prevChunkInfo.index||0;
	var offset=prevChunkInfo.offset||0;
	
	var frameNext=prevChunkInfo.frameNext||[];
	option||(option={});
	var frameSize=option.frameSize||1;
	if(option.frameType){
		frameSize=option.frameType=="mp3"?1152:1;
	};
	
	var nLen=pcmDatas.length;
	if(index>nLen+1){
		CLog("SampleData appears to have received an unreset chunk "+index+">"+nLen,3);
	};
	var size=0;
	for(var i=index;i<nLen;i++){
		size+=pcmDatas[i].length;
	};
	size=Math.max(0,size-Math.floor(offset));
	
	// Resampling https://www.cnblogs.com/blqw/p/3782420.html
	var step=pcmSampleRate/newSampleRate;
	if(step>1){// Target rate is lower than source rate: downsample
		size=Math.floor(size/step);
	}else{// Target rate is higher than source rate: skip interpolation
		step=1;
		newSampleRate=pcmSampleRate;
	};
	
	size+=frameNext.length;
	var res=new Int16Array(size);
	var idx=0;
	// Prepend leftover samples from previous partial frame
	for(var i=0;i<frameNext.length;i++){
		res[idx]=frameNext[i];
		idx++;
	};
	// Process samples
	for (;index<nLen;index++) {
		var o=pcmDatas[index];
		var i=offset,il=o.length;
		while(i<il){
			// res[idx]=o[Math.round(i)]; Simple nearest-neighbor sampling
			
			// https://www.cnblogs.com/xiaoqi/p/6993912.html
			// Linear interpolation between adjacent points for better audio quality
			var before = Math.floor(i);
			var after = Math.ceil(i);
			var atPoint = i - before;
			
			var beforeVal=o[before];
			var afterVal=after<il ? o[after]
				: (// Next point out of bounds, peek into next chunk
					(pcmDatas[index+1]||[beforeVal])[0]||0
				);
			res[idx]=beforeVal+(afterVal-beforeVal)*atPoint;
			
			idx++;
			i+=step;// Step forward
		};
		offset=i-il;
	};
	// Frame alignment
	frameNext=null;
	var frameNextSize=res.length%frameSize;
	if(frameNextSize>0){
		var u8Pos=(res.length-frameNextSize)*2;
		frameNext=new Int16Array(res.buffer.slice(u8Pos));
		res=new Int16Array(res.buffer.slice(0,u8Pos));
	};
	
	return {
		index:index
		,offset:offset
		
		,frameNext:frameNext
		,sampleRate:newSampleRate
		,data:res
	};
};


/*Calculate volume percentage
pcmAbsSum: Sum of absolute values of all Int16 PCM samples
pcmLength: Number of PCM samples
Returns: 0-100 percentage value
Note: This is not in decibels, hence not named volume*/
Recorder.PowerLevel=function(pcmAbsSum,pcmLength){
	/*Volume calculation https://blog.csdn.net/jody1989/article/details/73480259
	Higher-sensitivity algorithm:
		Cap max sensitivity value at 10000
			Linear curve: poor at low volume
				power/10000*100 
			Logarithmic curve: good at low volume, requires min threshold
				(1+Math.log10(power/10000))*100
	*/
	var power=(pcmAbsSum/pcmLength) || 0;//NaN
	var level;
	if(power<1251){// 1250 yields 10%; use linear scaling for quieter audio
		level=Math.round(power/1250*10);
	}else{
		level=Math.round(Math.min(100,Math.max(0,(1+Math.log(power/10000)/Math.log(10))*100)));
	};
	return level;
};

/*Calculate audio level in dBFS (decibels relative to full scale)
maxSample: Maximum absolute 16-bit PCM sample (peak level), or average absolute sample value
Returns: -100~0 (max 0dB, min -100 representing -infinity)
*/
Recorder.PowerDBFS=function(maxSample){
	var val=Math.max(0.1, maxSample||0),Pref=0x7FFF;
	val=Math.min(val,Pref);
	//https://www.logiclocmusic.com/can-you-tell-the-decibel/
	//https://blog.csdn.net/qq_17256689/article/details/120442510
	val=20*Math.log(val/Pref)/Math.log(10);
	return Math.max(-100,Math.round(val));
};




// Timestamped log output; can be replaced with an empty function to silence logs
// CLog(msg,errOrLogMsg, logMsg...) When err is a number: 1=error, 2=log (default), 3=warn; otherwise treated as log content. First arg cannot be an object because it is concatenated with the timestamp.
Recorder.CLog=function(msg,err){
	var now=new Date();
	var t=("0"+now.getMinutes()).substr(-2)
		+":"+("0"+now.getSeconds()).substr(-2)
		+"."+("00"+now.getMilliseconds()).substr(-3);
	var recID=this&&this.envIn&&this.envCheck&&this.id;
	var arr=["["+t+" "+RecTxt+(recID?":"+recID:"")+"]"+msg];
	var a=arguments,console=window.console||{};
	var i=2,fn=console.log;
	if(typeof(err)=="number"){
		fn=err==1?console.error:err==3?console.warn:fn;
	}else{
		i=1;
	};
	for(;i<a.length;i++){
		arr.push(a[i]);
	};
	if(IsLoser){// Legacy browser fallback to avoid runtime exceptions
		fn&&fn("[IsLoser]"+arr[0],arr.length>1?arr:"");
	}else{
		fn.apply(console,arr);
	};
};
var CLog=function(){ Recorder.CLog.apply(this,arguments); };
var IsLoser=true;try{IsLoser=!console.log.apply;}catch(e){};




var ID=0;
function initFn(set){
	this.id=++ID;
	
	// If traffic statistics are enabled, send a tracking image request here
	Traffic();
	
	
	var o={
		type:"mp3" // Output type: mp3, wav; wav produces very large files, whereas mp3 encoder increases JS bundle size
		,bitRate:16 // Bit rate: 16 or 8 bit for wav; for MP3: 8kbps (~1k/s), 16kbps (~2k/s) for small files
		
		,sampleRate:16000 // Sample rate: wav size = sampleRate * duration; for mp3 mainly affects low bitrates.
					// wav accepts any value; mp3 supports: 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000
					// Sample rate reference: https://www.cnblogs.com/devin87/p/mp3-recorder.html
		
		,onProcess:NOOP // fn(buffers,powerLevel,bufferDuration,bufferSampleRate,newBufferIdx,asyncEnd) buffers=[[Int16,...],...]: buffered PCM chunks since recording started; powerLevel: 0-100; bufferDuration: ms; bufferSampleRate: buffer sample rate; newBufferIdx: starting index of newly added chunks; asyncEnd:fn() must be called when async onProcess (returning true) completes.
		
		// *******Advanced Settings******
		// ,sourceStream:MediaStream Object
				// Optional: provide a MediaStream directly to record/process audio from it (exclusive to this Recorder instance); otherwise records from microphone via getUserMedia (shared globally)
				// Examples: captureStream() from audio/video elements, WebRTC remote stream, or custom MediaStream
				// Note: stream must contain at least one Audio Track, otherwise open will fail
		
		// ,audioTrackSet:{ deviceId:"",groupId:"", autoGainControl:true, echoCancellation:true, noiseSuppression:true }
				// Audio constraints for getUserMedia microphone recording (deviceId, echo cancellation, noise suppression, etc.); values are not guaranteed to take effect
				// Because the microphone stream is shared globally, close before reopening after changing settings
				// Reference: https://developer.mozilla.org/en-US/docs/Web/API/MediaTrackConstraints
		
		// ,disableEnvInFix:false Internal flag to disable audio loss compensation when the device stalls
		
		// ,takeoffEncodeChunk:NOOP // fn(chunkBytes) chunkBytes=[Uint8,...]: intercept real-time encoder output chunks directly; encoder stops storing audio internally, so stop() returns a 0-byte blob. Currently only supported by mp3 real-time encoding.
	};
	
	for(var k in set){
		o[k]=set[k];
	};
	this.set=o;
	
	this._S=9;// Stop sync lock: stop can prevent pending start during open
	this.Sync={O:9,C:9};// Same structure as Recorder.Sync but instance-local to simplify code logic
};
// Sync lock controlling contention on Stream; allows close to interrupt async open and hands Stream ownership to the newest open
Recorder.Sync={/*open*/O:9,/*close*/C:9};

Recorder.prototype=initFn.prototype={
	CLog:CLog
	
	// Target store for stream-related data: current instance if sourceStream is provided, otherwise global Recorder
	,_streamStore:function(){
		if(this.set.sourceStream){
			return this;
		}else{
			return Recorder;
		}
	}
	
	// Open recording resources: True(), False(msg,isUserNotAllow); must call close when done. Async; can be called repeatedly or to test recording availability.
	,open:function(True,False){
		var This=this,streamStore=This._streamStore();
		True=True||NOOP;
		var failCall=function(errMsg,isUserNotAllow){
			isUserNotAllow=!!isUserNotAllow;
			This.CLog("Recording open failed: "+errMsg+",isUserNotAllow:"+isUserNotAllow,1);
			False&&False(errMsg,isUserNotAllow);
		};
		
		var ok=function(){
			This.CLog("open ok id:"+This.id);
			True();
			
			This._SO=0;// Clear stop block on start inside open
		};
		
		
		// Sync lock
		var Lock=streamStore.Sync;
		var lockOpen=++Lock.O,lockClose=Lock.C;
		This._O=This._O_=lockOpen;// Remember current open; if changed, block close assuming a newer instance took over
		This._SO=This._S;// Remember stop during open; any stop mid-open prevents start from proceeding
		var lockFail=function(){
			// Allow multiple opens, but disallow any close or self-close
			if(lockClose!=Lock.C || !This._O){
				var err="open cancelled";
				if(lockOpen==Lock.O){
					// No newer open; close was called to cancel, ensure close takes effect cleanly
					This.close();
				}else{
					err="open interrupted";
				};
				failCall(err);
				return true;
			};
		};
		
		// Environment configuration check
		var checkMsg=This.envCheck({envName:"H5",canProcess:true});
		if(checkMsg){
			failCall("Cannot record: "+checkMsg);
			return;
		};
		
		
		// ***********Audio stream provided directly************
		if(This.set.sourceStream){
			if(!Recorder.GetContext()){
				failCall("This browser does not support recording from a stream");
				return;
			};
			
			Disconnect(streamStore);// May have been opened previously; disconnect first
			This.Stream=This.set.sourceStream;
			This.Stream._call={};
			
			try{
				Connect(streamStore);
			}catch(e){
				failCall("Failed to open recording from stream: "+e.message);
				return;
			}
			ok();
			return;
		};
		
		
		// ***********Open microphone to obtain global audio stream************
		var codeFail=function(code,msg){
			try{// Check cross-origin restriction first
				window.top.a;
			}catch(e){
				failCall('No permission to record (cross-origin; try adding microphone policy to iframe, e.g. allow="camera;microphone")');
				return;
			};
			
			if(/Permission|Allow/i.test(code)){
				failCall("User denied recording permission",true);
			}else if(window.isSecureContext===false){
				failCall("Browser blocks recording on insecure pages; enable HTTPS to resolve");
			}else if(/Found/i.test(code)){// May be missing device due to insecure context
				failCall(msg+", no microphone available");
			}else{
				failCall(msg);
			};
		};
		
		
		// If already open and active, no need to open again
		if(Recorder.IsOpen()){
			ok();
			return;
		};
		if(!Recorder.Support()){
			codeFail("","This browser does not support recording");
			return;
		};
				
		// Request permission; browser will prompt if not previously granted
		var f1=function(stream){
			// https://github.com/xiangyuecn/Recorder/issues/14 track.readyState!="live" may occur shortly after callback; delay slightly to ensure true async without affecting normal browsers
			setTimeout(function(){
				stream._call={};
				var oldStream=Recorder.Stream;
				if(oldStream){
					Disconnect(); // Disconnect existing stream; any pending old Connect terminates automatically
					stream._call=oldStream._call;
				};
				Recorder.Stream=stream;
				if(lockFail())return;
				
				if(Recorder.IsOpen()){
					if(oldStream)This.CLog("Detected multiple concurrent open calls",1);
					
					Connect(streamStore,1);
					ok();
				}else{
					failCall("Recording inactive: no audio stream");
				};
			},100);
		};
		var f2=function(e){
			var code=e.name||e.message||e.code+":"+e;
			This.CLog("Error requesting recording permission",1,e);
			
			codeFail(code,"Unable to record: "+code);
		};
		
		var trackSet={
			noiseSuppression:false // Disable noise suppression by default for raw audio and to avoid mobile quirks (e.g. lower system playback volume)
			,echoCancellation:false // Echo cancellation
		};
		var trackSet2=This.set.audioTrackSet;
		for(var k in trackSet2)trackSet[k]=trackSet2[k];
		trackSet.sampleRate=Recorder.Ctx.sampleRate;// Must specify sample rate, otherwise mobile MediaRecorder defaults to 16k
		
		try{
			var pro=Recorder.Scope[getUserMediaTxt]({audio:trackSet},f1,f2);
		}catch(e){// Fallback if trackSet is unsupported
			This.CLog(getUserMediaTxt,3,e);
			pro=Recorder.Scope[getUserMediaTxt]({audio:true},f1,f2);
		};
		if(pro&&pro.then){
			pro.then(f1)[CatchTxt](f2); // Keyword workaround to keep "catch" as string during minification
		};
	}
	// Close and release recording resources
	,close:function(call){
		call=call||NOOP;
		
		var This=this,streamStore=This._streamStore();
		This._stop();
		
		var Lock=streamStore.Sync;
		This._O=0;
		if(This._O_!=Lock.O){
			// Ownership of the singleton Stream has moved to a newer instance; do not close here
			This.CLog("close ignored (multiple rec instances opened concurrently; only the last one will actually close)",3);
			call();
			return;
		};
		Lock.C++;// Acquire ownership
		
		Disconnect(streamStore);
		
		This.CLog("close");
		call();
	}
	
	
	
	
	
	/*Mock a segment of recorded audio so stop can encode it; provide PCM data [1,2,3...] and PCM sample rate*/
	,mock:function(pcmData,pcmSampleRate){
		var This=this;
		This._stop();// Clean up existing resources
		
		This.isMock=1;
		This.mockEnvInfo=null;
		This.buffers=[pcmData];
		This.recSize=pcmData.length;
		This[srcSampleRateTxt]=pcmSampleRate;
		return This;
	}
	,envCheck:function(envInfo){// Check platform environment availability; returns "" if OK or an error message
		//envInfo={envName:"H5",canProcess:true}
		var errMsg,This=this,set=This.set;
		
		// Check CPU endianness; reject rare big-endian architectures since TypedArray byte order is untested there
		var tag="CPU_BE";
		if(!errMsg && !Recorder[tag] && window.Int8Array && !new Int8Array(new Int32Array([1]).buffer)[0]){
			Traffic(tag); // If traffic statistics are enabled, send a tracking image request here
			errMsg="Unsupported "+tag+" architecture";
		};
		
		// Encoder-specific environment check
		if(!errMsg){
			var type=set.type;
			if(This[type+"_envCheck"]){// Encoder implements environment check
				errMsg=This[type+"_envCheck"](envInfo,set);
			}else{// Manual validation when encoder has no check
				if(set.takeoffEncodeChunk){
					errMsg=type+" type"+(This[type]?"":" (encoder not loaded)")+" does not support takeoffEncodeChunk";
				};
			};
		};
		
		return errMsg||"";
	}
	,envStart:function(mockEnvInfo,sampleRate){// Platform-specific start initialization
		var This=this,set=This.set;
		This.isMock=mockEnvInfo?1:0;// Non-H5 environments enable mock and supply envInfo for envCheck
		This.mockEnvInfo=mockEnvInfo;
		This.buffers=[];// Data buffers
		This.recSize=0;// Total sample count
		
		This.envInLast=0;// Timestamp of last audio chunk received by envIn
		This.envInFirst=0;// Recording start timestamp of first audio chunk
		This.envInFix=0;// Total compensated duration
		This.envInFixTs=[];// Compensation sliding window list
		
		// engineCtx needs the final sample rate determined upfront
		var setSr=set[sampleRateTxt];
		if(setSr>sampleRate){
			set[sampleRateTxt]=sampleRate;
		}else{ setSr=0 }
		This[srcSampleRateTxt]=sampleRate;
		This.CLog(srcSampleRateTxt+": "+sampleRate+" set."+sampleRateTxt+": "+set[sampleRateTxt]+(setSr?" ignored "+setSr:""), setSr?3:0);
		
		This.engineCtx=0;
		// This type supports real-time Worker transcoding
		if(This[set.type+"_start"]){
			var engineCtx=This.engineCtx=This[set.type+"_start"](set);
			if(engineCtx){
				engineCtx.pcmDatas=[];
				engineCtx.pcmSize=0;
			};
		};
	}
	,envResume:function(){// Platform-independent resume
		// Reset compensation counter
		this.envInFixTs=[];
	}
	,envIn:function(pcm,sum){// Platform-independent pcm[Int16] input
		var This=this,set=This.set,engineCtx=This.engineCtx;
		var bufferSampleRate=This[srcSampleRateTxt];
		var size=pcm.length;
		var powerLevel=Recorder.PowerLevel(sum,size);
		
		var buffers=This.buffers;
		var bufferFirstIdx=buffers.length;// Earlier buffers were already processed by onProcess and must not be modified
		buffers.push(pcm);
		
		// Preserved in case engineCtx replaces buffers below
		var buffersThis=buffers;
		var bufferFirstIdxThis=bufferFirstIdx;
		
		// Lag loss compensation: if device stalls and H5 drops samples, playback speeds up and duration shortens; insert silence frames when >1/3 is lost in the sliding window (after >=6 inputs or >1s)
		var now=Date.now();
		var pcmTime=Math.round(size/bufferSampleRate*1000);
		This.envInLast=now;
		if(This.buffers.length==1){// Record start time of first audio chunk
			This.envInFirst=now-pcmTime;
		};
		var envInFixTs=This.envInFixTs;
		envInFixTs.splice(0,0,{t:now,d:pcmTime});
		// Maintain a 3-second sliding window; pauses longer than 3s are not compensated
		var tsInStart=now,tsPcm=0;
		for(var i=0;i<envInFixTs.length;i++){
			var o=envInFixTs[i];
			if(now-o.t>3000){
				envInFixTs.length=i;
				break;
			};
			tsInStart=o.t;
			tsPcm+=o.d;
		};
		// Enough data collected; check if compensation is needed
		var tsInPrev=envInFixTs[1];
		var tsIn=now-tsInStart;
		var lost=tsIn-tsPcm;
		if( lost>tsIn/3 && (tsInPrev&&tsIn>1000 || envInFixTs.length>=6) ){
			// Excessive loss detected, compensate
			var addTime=now-tsInPrev.t-pcmTime;// Milliseconds lost since previous input
			if(addTime>pcmTime/5){// Loss exceeds 1/5 of current frame
				var fixOpen=!set.disableEnvInFix;
				This.CLog("["+now+"]"+(fixOpen?"Compensated ":"Uncompensated ")+addTime+"ms",3);
				This.envInFix+=addTime;
				
				// Fill gap with silence
				if(fixOpen){
					var addPcm=new Int16Array(addTime*bufferSampleRate/1000);
					size+=addPcm.length;
					buffers.push(addPcm);
				};
			};
		};
		
		
		var sizeOld=This.recSize,addSize=size;
		var bufferSize=sizeOld+addSize;
		This.recSize=bufferSize;// Corrected after onProcess in case new data was modified
		
		
		// Real-time Worker transcoding
		if(engineCtx){
			// Convert to configured sample rate
			var chunkInfo=Recorder.SampleData(buffers,bufferSampleRate,set[sampleRateTxt],engineCtx.chunkInfo);
			engineCtx.chunkInfo=chunkInfo;
			
			sizeOld=engineCtx.pcmSize;
			addSize=chunkInfo.data.length;
			bufferSize=sizeOld+addSize;
			engineCtx.pcmSize=bufferSize;// Corrected after onProcess in case new data was modified
			
			buffers=engineCtx.pcmDatas;
			bufferFirstIdx=buffers.length;
			buffers.push(chunkInfo.data);
			bufferSampleRate=chunkInfo[sampleRateTxt];
		};
		
		var duration=Math.round(bufferSize/bufferSampleRate*1000);
		var bufferNextIdx=buffers.length;
		var bufferNextIdxThis=buffersThis.length;
		
		// Support async buffer processing
		var asyncEnd=function(){
			// Recalculate size: async already subtracted addSize, sync subtracts it now before recounting
			var num=asyncBegin?0:-addSize;
			var hasClear=buffers[0]==null;
			for(var i=bufferFirstIdx;i<bufferNextIdx;i++){
				var buffer=buffers[i];
				if(buffer==null){// Memory was explicitly freed (e.g. long real-time streaming)
					hasClear=1;
				}else{
					num+=buffer.length;
					
					// Push to background real-time encoder
					if(engineCtx&&buffer.length){
						This[set.type+"_encode"](engineCtx,buffer);
					};
				};
			};
			
			// Synchronously clear unused This.buffers when engineCtx is active
			if(hasClear && engineCtx){
				var i=bufferFirstIdxThis;
				if(buffersThis[0]){
					i=0;
				};
				for(;i<bufferNextIdxThis;i++){
					buffersThis[i]=null;
				};
			};
			
			// Account for cleared buffers: restore addSize if async clear occurred
			if(hasClear){
				num=asyncBegin?addSize:0;
				
				buffers[0]=null;// Fully cleared
			};
			if(engineCtx){
				engineCtx.pcmSize+=num;
			}else{
				This.recSize+=num;
			};
		};
		// Real-time callback: may modify or replace newly added chunks, but must not modify earlier chunks or resize outer array
		var asyncBegin=0,procTxt="rec.set.onProcess";
		try{
			asyncBegin=set.onProcess(buffers,powerLevel,duration,bufferSampleRate,bufferFirstIdx,asyncEnd);
		}catch(e){
			// Do not use CLog here so the console avoids spamming duplicate error messages
			console.error(procTxt+" callback must not throw exceptions",e);
		};
		
		var slowT=Date.now()-now;
		if(slowT>10 && This.envInFirst-now>1000){ // Start onProcess performance monitoring after 1 second
			This.CLog(procTxt+" slow performance, took "+slowT+"ms",3);
		};
		
		if(asyncBegin===true){
			// Async mode enabled: onProcess took ownership of new buffers, clear them immediately
			var hasClear=0;
			for(var i=bufferFirstIdx;i<bufferNextIdx;i++){
				if(buffers[i]==null){// Explicitly freed memory is invalid when entering async mode
					hasClear=1;
				}else{
					buffers[i]=new Int16Array(0);
				};
			};
			
			if(hasClear){
				This.CLog("Cannot clear buffers before entering async mode",3);
			}else{
				// Restore size until asyncEnd recounts modified buffers
				if(engineCtx){
					engineCtx.pcmSize-=addSize;
				}else{
					This.recSize-=addSize;
				};
			};
		}else{
			asyncEnd();
		};
	}
	
	
	
	
	// Start recording (requires open first); safe whenever open succeeded
	,start:function(){
		var This=this,ctx=Recorder.Ctx;
		
		var isOpen=1;
		if(This.set.sourceStream){// Direct stream provided: only check whether open was called
			if(!This.Stream){
				isOpen=0;
			}
		}else if(!Recorder.IsOpen()){// Check whether global microphone is open and active
			isOpen=0;
		};
		if(!isOpen){
			This.CLog("Not open",1);
			return;
		};
		This.CLog("Start recording");
		
		This._stop();
		This.state=3;// 0: idle, 1: recording, 2: paused, 3: waiting for ctx resume
		This.envStart(null, ctx[sampleRateTxt]);
		
		// Check whether stop was called during open
		if(This._SO&&This._SO+1!=This._S){// _stop was just called once above
			// stop was called before open finished; abort start
			This.CLog("start interrupted",3);
			return;
		};
		This._SO=0;
		
		var end=function(){
			if(This.state==3){
				This.state=1;
				This.resume();
			}
		};
		if(ctx.state=="suspended"){
			var tag="AudioContext resume: ";
			This.CLog(tag+"wait...");
			ctx.resume().then(function(){
				This.CLog(tag+ctx.state);
				end();
			})[CatchTxt](function(e){ // Rare; may not affect recording
				This.CLog(tag+ctx.state+" may be unable to record: "+e.message,1,e);
				end();
			});
		}else{
			end();
		};
	}
	/*Pause recording*/
	,pause:function(){
		var This=this;
		if(This.state){
			This.state=2;
			This.CLog("pause");
			delete This._streamStore().Stream._call[This.id];
		};
	}
	/*Resume recording*/
	,resume:function(){
		var This=this;
		if(This.state){
			This.state=1;
			This.CLog("resume");
			This.envResume();
			
			var stream=This._streamStore().Stream;
			stream._call[This.id]=function(pcm,sum){
				if(This.state==1){
					This.envIn(pcm,sum);
				};
			};
			ConnAlive(stream);// AudioWorklet only runs after ctx is active
		};
	}
	
	
	
	
	,_stop:function(keepEngine){
		var This=this,set=This.set;
		if(!This.isMock){
			This._S++;
		};
		if(This.state){
			This.pause();
			This.state=0;
		};
		if(!keepEngine && This[set.type+"_stop"]){
			This[set.type+"_stop"](This.engineCtx);
			This.engineCtx=0;
		};
	}
	/*
	Stop recording and return the recorded audio Blob
		True(blob,duration) blob: recorded audio in audio/mp3|wav format
							duration: recording duration in milliseconds
		False(msg)
		autoClose:false Optional, whether to automatically call close (default false)
	*/
	,stop:function(True,False,autoClose){
		var This=this,set=This.set,t1;
		var envInMS=This.envInLast-This.envInFirst, envInLen=envInMS&&This.buffers.length; // May not have started
		This.CLog("stop-start delta "+(envInMS?envInMS+"ms fix "+This.envInFix+"ms"+" envIn:"+envInLen+" fps:"+(envInLen/envInMS*1000).toFixed(1):"-"));
		
		var end=function(){
			This._stop();// Fully shut down engineCtx
			if(autoClose){
				This.close();
			};
		};
		var err=function(msg){
			This.CLog("Stop recording failed: "+msg,1);
			False&&False(msg);
			end();
		};
		var ok=function(blob,duration){
			This.CLog("Stop recording, encoding took "+(Date.now()-t1)+"ms, audio duration "+duration+"ms, file size "+blob.size+"b");
			if(set.takeoffEncodeChunk){// Output intercepted, blob length is 0
				This.CLog("With takeoffEncodeChunk enabled, stop returns a 0-byte blob with no audio data",3);
			}else if(blob.size<Math.max(100,duration/2)){// Less than 0.5k per second?
				err("Generated "+set.type+" is invalid");
				return;
			};
			True&&True(blob,duration);
			end();
		};
		if(!This.isMock){
			var isCtxWait=This.state==3;
			if(!This.state || isCtxWait){
				err("Recording not started"+(isCtxWait?", no user interaction before starting caused AudioContext not to run":""));
				return;
			};
			This._stop(true);
		};
		var size=This.recSize;
		if(!size){
			err("No audio captured");
			return;
		};
		if(!This.buffers[0]){
			err("Audio buffers were released");
			return;
		};
		if(!This[set.type]){
			err(set.type+" encoder not loaded");
			return;
		};
		
		// Environment check for mock calls (open already checked non-mock calls)
		if(This.isMock){
			var checkMsg=This.envCheck(This.mockEnvInfo||{envName:"mock",canProcess:false});// Mock without envInfo has no onProcess callback
			if(checkMsg){
				err("Recording error: "+checkMsg);
				return;
			};
		};
		
		// Real-time Worker transcoding completion
		var engineCtx=This.engineCtx;
		if(This[set.type+"_complete"]&&engineCtx){
			var duration=Math.round(engineCtx.pcmSize/set[sampleRateTxt]*1000);// Slight length difference vs buffers is due to continuous resampling precision
			
			t1=Date.now();
			This[set.type+"_complete"](engineCtx,function(blob){
				ok(blob,duration);
			},err);
			return;
		};
		
		// Standard UI-thread transcoding and resampling
		t1=Date.now();
		var chunk=Recorder.SampleData(This.buffers,This[srcSampleRateTxt],set[sampleRateTxt]);
		
		set[sampleRateTxt]=chunk[sampleRateTxt];
		var res=chunk.data;
		var duration=Math.round(res.length/set[sampleRateTxt]*1000);
		
		This.CLog("Resampled "+size+"->"+res.length+" took: "+(Date.now()-t1)+"ms");
		
		setTimeout(function(){
			t1=Date.now();
			This[set.type](res,function(blob){
				ok(blob,duration);
			},function(msg){
				err(msg);
			});
		});
	}

};

if(window[RecTxt]){
	CLog("Duplicate import of "+RecTxt,3);
	window[RecTxt].Destroy();
};
window[RecTxt]=Recorder;




// =======Extract PCM from WebM byte stream; returns Float32Array on success, null||-1 on failure=====
var WebM_Extract=function(inBytes, scope){
	if(!scope.pos){
		scope.pos=[0]; scope.tracks={}; scope.bytes=[];
	};
	var tracks=scope.tracks, position=[scope.pos[0]];
	var endPos=function(){ scope.pos[0]=position[0] };
	
	var sBL=scope.bytes.length;
	var bytes=new Uint8Array(sBL+inBytes.length);
	bytes.set(scope.bytes); bytes.set(inBytes,sBL);
	scope.bytes=bytes;
	
	// Read file header and Track info first
	if(!scope._ht){
		readMatroskaVInt(bytes, position);//EBML Header
		readMatroskaBlock(bytes, position);// Skip EBML Header content
		if(!BytesEq(readMatroskaVInt(bytes, position), [0x18,0x53,0x80,0x67])){
			return;// Segment not recognized
		}
		readMatroskaVInt(bytes, position);// Skip Segment length value
		while(position[0]<bytes.length){
			var eid0=readMatroskaVInt(bytes, position);
			var bytes0=readMatroskaBlock(bytes, position);
			var pos0=[0],audioIdx=0;
			if(!bytes0)return;// Incomplete data, wait for more buffer
			// Complete Track data: iterate TrackEntry
			if(BytesEq(eid0, [0x16,0x54,0xAE,0x6B])){
				while(pos0[0]<bytes0.length){
					var eid1=readMatroskaVInt(bytes0, pos0);
					var bytes1=readMatroskaBlock(bytes0, pos0);
					var pos1=[0],track={channels:0,sampleRate:0};
					if(BytesEq(eid1, [0xAE])){//TrackEntry
						while(pos1[0]<bytes1.length){
							var eid2=readMatroskaVInt(bytes1, pos1);
							var bytes2=readMatroskaBlock(bytes1, pos1);
							var pos2=[0];
							if(BytesEq(eid2, [0xD7])){//Track Number
								var val=BytesInt(bytes2);
								track.number=val;
								tracks[val]=track;
							}else if(BytesEq(eid2, [0x83])){//Track Type
								var val=BytesInt(bytes2);
								if(val==1) track.type="video";
								else if(val==2) {
									track.type="audio";
									if(!audioIdx) scope.track0=track;
									track.idx=audioIdx++;
								}else track.type="Type-"+val;
							}else if(BytesEq(eid2, [0x86])){//Track Codec
								var str="";
								for(var i=0;i<bytes2.length;i++){
									str+=String.fromCharCode(bytes2[i]);
								}
								track.codec=str;
							}else if(BytesEq(eid2, [0xE1])){
								while(pos2[0]<bytes2.length){// Iterate Audio properties
									var eid3=readMatroskaVInt(bytes2, pos2);
									var bytes3=readMatroskaBlock(bytes2, pos2);
									// Sample rate, bit depth, channels
									if(BytesEq(eid3, [0xB5])){
										var val=0,arr=new Uint8Array(bytes3.reverse()).buffer;
										if(bytes3.length==4) val=new Float32Array(arr)[0];
										else if(bytes3.length==8) val=new Float64Array(arr)[0];
										else CLog("WebM Track !Float",1,bytes3);
										track[sampleRateTxt]=Math.round(val);
									}else if(BytesEq(eid3, [0x62,0x64])) track.bitDepth=BytesInt(bytes3);
									else if(BytesEq(eid3, [0x9F])) track.channels=BytesInt(bytes3);
								}
							}
						}
					}
				};
				scope._ht=1;
				CLog("WebM Tracks",tracks);
				endPos();
				break;
			}
		}
	}
	
	// Validate audio parameters; reject if format does not match expectations
	var track0=scope.track0;
	if(!track0)return;
	if(track0.bitDepth==16 && /FLOAT/i.test(track0.codec)){
		track0.bitDepth=32; // Chrome v66 actually outputs 32-bit float
		CLog("WebM changed 16-bit to 32-bit",3);
	}
	if(track0[sampleRateTxt]!=scope[sampleRateTxt] || track0.bitDepth!=32 || track0.channels<1 || !/(\b|_)PCM\b/i.test(track0.codec)){
		scope.bytes=[];// Unexpected format, cannot process; clear buffer
		if(!scope.bad)CLog("WebM Track unexpected",3,scope);
		scope.bad=1;
		return -1;
	}
	
	// Iterate SimpleBlock elements inside Cluster
	var datas=[],dataLen=0;
	while(position[0]<bytes.length){
		var eid1=readMatroskaVInt(bytes, position);
		var bytes1=readMatroskaBlock(bytes, position);
		if(!bytes1)break;// Incomplete data, wait for more buffer
		if(BytesEq(eid1, [0xA3])){// Complete SimpleBlock data
			var trackNo=bytes1[0]&0xf;
			var track=tracks[trackNo];
			if(!track){// Should not happen; corrupted data?
				CLog("WebM !Track"+trackNo,1,tracks);
			}else if(track.idx===0){
				var u8arr=new Uint8Array(bytes1.length-4);
				for(var i=4;i<bytes1.length;i++){
					u8arr[i-4]=bytes1[i];
				}
				datas.push(u8arr); dataLen+=u8arr.length;
			}
		}
		endPos();
	}
	
	if(dataLen){
		var more=new Uint8Array(bytes.length-scope.pos[0]);
		more.set(bytes.subarray(scope.pos[0]));
		scope.bytes=more; // Clear already-read buffered data
		scope.pos[0]=0;
		
		var u8arr=new Uint8Array(dataLen); // Collected audio data
		for(var i=0,i2=0;i<datas.length;i++){
			u8arr.set(datas[i],i2);
			i2+=datas[i].length;
		}
		var arr=new Float32Array(u8arr.buffer);
		
		if(track0.channels>1){// Multi-channel: extract first channel
			var arr2=[];
			for(var i=0;i<arr.length;){
				arr2.push(arr[i]);
				i+=track0.channels;
			}
			arr=new Float32Array(arr2);
		};
		return arr;
	}
};
// Check whether two byte arrays have identical contents
var BytesEq=function(bytes1,bytes2){
	if(!bytes1 || bytes1.length!=bytes2.length) return false;
	if(bytes1.length==1) return bytes1[0]==bytes2[0];
	for(var i=0;i<bytes1.length;i++){
		if(bytes1[i]!=bytes2[i]) return false;
	}
	return true;
};
// Convert big-endian byte array to integer
var BytesInt=function(bytes){
	var s="";// 0-8 bytes; JS bitwise ops only support 4 bytes
	for(var i=0;i<bytes.length;i++){var n=bytes[i];s+=(n<16?"0":"")+n.toString(16)};
	return parseInt(s,16)||0;
};
// Read a variable-length integer byte array
var readMatroskaVInt=function(arr,pos,trim){
	var i=pos[0];
	if(i>=arr.length)return;
	var b0=arr[i],b2=("0000000"+b0.toString(2)).substr(-8);
	var m=/^(0*1)(\d*)$/.exec(b2);
	if(!m)return;
	var len=m[1].length, val=[];
	if(i+len>arr.length)return;
	for(var i2=0;i2<len;i2++){ val[i2]=arr[i]; i++; }
	if(trim) val[0]=parseInt(m[2]||'0',2);
	pos[0]=i;
	return val;
};
// Read a length-prefixed content byte array
var readMatroskaBlock=function(arr,pos){
	var lenVal=readMatroskaVInt(arr,pos,1);
	if(!lenVal)return;
	var len=BytesInt(lenVal);
	var i=pos[0], val=[];
	if(len<0x7FFFFFFF){ // Max value indicates unknown length
		if(i+len>arr.length)return;
		for(var i2=0;i2<len;i2++){ val[i2]=arr[i]; i++; }
	}
	pos[0]=i;
	return val;
};
// =====End WebM Reader=====




// 1-pixel image URL for traffic statistics; set to empty to disable
Recorder.TrafficImgUrl="//ia.51.la/go1?id=20469973&pvFlag=1";
var Traffic=Recorder.Traffic=function(report){
	report=report?"/"+RecTxt+"/Report/"+report:"";
	var imgUrl=Recorder.TrafficImgUrl;
	if(imgUrl){
		var data=Recorder.Traffic;
		var m=/^(https?:..[^\/#]*\/?)[^#]*/i.exec(location.href)||[];
		var host=(m[1]||"http://file/");
		var idf=(m[0]||host)+report;
		
		if(imgUrl.indexOf("//")==0){
			// Prepend http/https scheme; required under file:// protocol
			if(/^https:/i.test(idf)){
				imgUrl="https:"+imgUrl;
			}else{
				imgUrl="http:"+imgUrl;
			};
		};
		if(report){
			imgUrl=imgUrl+"&cu="+encodeURIComponent(host+report);
		};
		
		if(!data[idf]){
			data[idf]=1;
			
			var img=new Image();
			img.src=imgUrl;
			CLog("Traffic Analysis Image: "+(report||RecTxt+".TrafficImgUrl="+Recorder.TrafficImgUrl));
		};
	};
};

}));