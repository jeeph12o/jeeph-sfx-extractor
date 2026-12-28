"""Offline regression checks with synthetic mixtures and a delayed video track."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import extract as e


class Extraction(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        t = np.arange(e.RATE)/e.RATE
        self.bed = .12*np.sin(2*np.pi*375*t)
        self.hit = np.zeros_like(t)
        self.hit[12000:12480] = np.random.default_rng(7).uniform(-.6,.6,480)
        self.src = self.root/'source mix.wav'
        e.write_wav(self.src,np.column_stack([self.bed+self.hit,self.bed]))

    def test_cleanup(self):
        side,_,_ = e.decode(self.src,0,'side')
        np.testing.assert_allclose(side[:,0],self.hit/2,atol=2e-7)
        reduced,_,_ = e.decode(self.src,0,'transient')
        bed_ratio = np.std(reduced[5000:10000,0])/np.std(self.bed[5000:10000])
        hit_ratio = np.std(reduced[12000:12480,0])/np.std(self.hit[12000:12480])
        print(f'Steady bed {20*np.log10(bed_ratio):.1f} dB; burst {20*np.log10(hit_ratio):.1f} dB')
        self.assertLess(bed_ratio,.15)
        self.assertGreater(hit_ratio,.8)

    def test_video(self):
        movie = self.root/'delayed.mkv'
        e.run('ffmpeg','-v','error','-f','lavfi','-i','color=size=64x64:rate=24:duration=2',
              '-itsoffset','0.25','-i',str(self.src),'-c:v','ffv1','-c:a','copy',str(movie))
        cuts = self.root/'cuts.csv'
        cuts.write_text('start_s,sync_s,end_s,label\n0.45,0.5,0.65,hit\n')
        out = self.root/'library'
        cmd = [sys.executable,'-B',e.__file__,str(movie),str(out),'--cuts',str(cuts)]
        e.run(*cmd)
        with (out/'cues.csv').open(encoding='utf-8-sig') as f:
            row = next(csv.DictReader(f))
        self.assertEqual((row['sync_frame'],row['sync_sample'],row['anchor_in_wav']),('12','24000','2400'))
        clip,_,_ = e.decode(out/row['file'],0,'raw')
        original,_,_ = e.decode(self.src,0,'raw')
        np.testing.assert_array_equal(clip,original[9600:19200])
        self.assertNotEqual(subprocess.run(cmd,capture_output=True).returncode,0)

    def test_detection(self):
        self.assertFalse(list(e.detect(np.zeros((1000,1)),9,16)))
        events = list(e.detect(np.tile(self.hit,3)[:,None],9,16))
        self.assertEqual([s for a,s,b,label in events],[12000,60000,108000])

    def test_scene(self):
        movie = self.root/'delayed.mkv'
        e.run('ffmpeg','-v','error','-f','lavfi','-i','color=size=64x64:rate=24:duration=2',
              '-itsoffset','0.25','-i',str(self.src),'-c:v','ffv1','-c:a','copy',str(movie))
        out = self.root/'window'
        cuts = self.root/'selected.csv'
        cuts.write_text('start_s,sync_s,end_s,label\n0.48,0.50,0.65,hit & metal\n')
        e.run(sys.executable,'-B',e.__file__,str(movie),str(out),'--cuts',str(cuts),
              '--start','0.48','--end','0.65','--fps','24000/1001')
        with (out/'cues.csv').open(encoding='utf-8-sig') as f:
            row = next(csv.DictReader(f))
        self.assertEqual((row['sync_sample'],row['anchor_in_wav'],row['samples']),('24000','960','8160'))
        self.assertEqual((row['fps'],row['sync_frame']),('24000/1001','12'))
        clip,_,_ = e.decode(out/row['file'],0,'raw')
        original,_,_ = e.decode(self.src,0,'raw')
        np.testing.assert_array_equal(clip,original[11040:19200])
        page = (out/'index.html').read_text(encoding='utf8')
        for text in ('hit &amp; metal','type="search"','<svg',row['file']):
            self.assertIn(text,page)

    def test_scene_limits(self):
        with self.assertRaisesRegex(ValueError,'Scene ends'):
            e.decode(self.src,0,'raw',.9,.8)
        with self.assertRaisesRegex(ValueError,'No usable audio'):
            e.decode(self.src,0,'raw',2,3)

    def test_surround(self):
        audio = self.root/'six.wav'
        e.run('ffmpeg','-v','error','-i',str(self.src),'-af',
              'pan=5.1|FC=c1|BL=c0-c1','-c:a','pcm_s24le',str(audio))
        reduced,_,_ = e.decode(audio,0,'surround')
        np.testing.assert_allclose(reduced[:,0],self.hit/2,atol=2e-7)
        np.testing.assert_array_equal(reduced[:,1],0)


if __name__ == '__main__':
    unittest.main()
