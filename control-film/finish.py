from film import names,tl,ff,draw,Path,subprocess,json
import wave
assert len(tl)==20 and json.loads(Path("timing.json").read_text("utf8"))==tl
with wave.open("score.wav") as w:assert w.getnframes()==tl[-1][1]*1000
Path('scenes.txt').write_text(''.join(f"file 'scene{i:02}.mp4'\n" for i in range(20)),'utf8')
s=';FFMETADATA1\ntitle=在发送之前 · 从可解释性到 AI 控制\n'
for i,(a,b,_) in enumerate(tl):
 s+=f'[CHAPTER]\nTIMEBASE=1/24\nSTART={a}\nEND={b}\ntitle={names[i]}\n'
Path('chapters.ffmeta').write_text(s,'utf8')
exe=ff.get_ffmpeg_exe()
subprocess.run([exe,'-v','error','-y','-f','concat','-safe','0','-i','scenes.txt','-i','score.wav','-i','chapters.ffmeta','-map','0:v:0','-map','1:a:0','-map_metadata','2','-map_chapters','2','-c:v','copy','-c:a','aac','-b:a','192k','-ar','48000','-movflags','+faststart','before-send.mp4'],check=True)

draw(1,tl[1][0]+96).crop((0,0,1920,900)).save("cover.jpg",quality=95)


