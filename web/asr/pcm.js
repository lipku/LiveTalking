/*
PCM encoder + encoding engine
https://github.com/xiangyuecn/Recorder

Encoding principle: The PCM data output by this encoder is simply the raw resampled buffers from Recorder, in 16-bit Little Endian format, with no actual compression/encoding applied.

The encoding code is nearly identical to wav.js: prepending a 44-byte WAV header to PCM produces a WAV file. To play PCM easily, convert it to WAV using the provided Recorder.pcm2wav helper.
*/
(function(){
"use strict";

Recorder.prototype.enc_pcm={
	stable:true
	,testmsg:"PCM is unencapsulated raw audio data and cannot be played directly; supports 8-bit and 16-bit (set via bitRate) with unlimited sample rates"
};
Recorder.prototype.pcm=function(res,True,False){
		var This=this,set=This.set
			,size=res.length
			,bitRate=set.bitRate==8?8:16;
		
		var buffer=new ArrayBuffer(size*(bitRate/8));
		var data=new DataView(buffer);
		var offset=0;
		
		// Write sample data
		if(bitRate==8) {
			for(var i=0;i<size;i++,offset++) {
				// 16-bit to 8-bit conversion (from Lei Xiaohua https://blog.csdn.net/sevennight1989/article/details/85376149): slightly clearer than blqw's proportional scaling, though both have noticeable noise
				var val=(res[i]>>8)+128;
				data.setInt8(offset,val,true);
			};
		}else{
			for (var i=0;i<size;i++,offset+=2){
				data.setInt16(offset,res[i],true);
			};
		};
		
		
		True(new Blob([data.buffer],{type:"audio/pcm"}));
	};





/**Convert PCM directly to WAV for playback; requires wav.js to be loaded as well
data: {
		sampleRate:16000 PCM sample rate
		bitRate:16 PCM bit depth: 8 or 16
		blob: Blob object
	}
	If a Blob is passed directly as data, defaults to 16-bit 16kHz (for testing only)
True(wavBlob,duration)
False(msg)
**/
Recorder.pcm2wav=function(data,True,False){
	if(data.slice && data.type!=null){// Blob for testing
		data={blob:data};
	};
	var sampleRate=data.sampleRate||16000,bitRate=data.bitRate||16;
	if(!data.sampleRate || !data.bitRate){
		console.warn("pcm2wav must provide sampleRate and bitRate");
	};
	if(!Recorder.prototype.wav){
		False("pcm2wav requires the wav encoder (wav.js) to be loaded first");
		return;
	};
	
	var reader=new FileReader();
	reader.onloadend=function(){
		var pcm;
		if(bitRate==8){
			// Convert 8-bit to 16-bit
			var u8arr=new Uint8Array(reader.result);
			pcm=new Int16Array(u8arr.length);
			for(var j=0;j<u8arr.length;j++){
				pcm[j]=(u8arr[j]-128)<<8;
			};
		}else{
			pcm=new Int16Array(reader.result);
		};
		
		Recorder({
			type:"wav"
			,sampleRate:sampleRate
			,bitRate:bitRate
		}).mock(pcm,sampleRate).stop(function(wavBlob,duration){
			True(wavBlob,duration);
		},False);
	};
	reader.readAsArrayBuffer(data.blob);
};



})();