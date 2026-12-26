import unittest
from types import SimpleNamespace
import numpy as np
from analysis import Tracker, coaching
from app import app


class PlantedLegTest(unittest.TestCase):
    def track(self,d=1):
        joints=np.zeros((5,33,2))
        joints[:,23:25,0]=20
        joints[:,25,:]=[20,20]
        joints[:,27,:]=[20+12*d,40]
        joints[3,27,:]=[20+6*d,40]
        joints[4,27,:]=[20,40]
        return SimpleNamespace(times=np.arange(5)/30,joints=joints,
            positions=[(0,0,30)]*5,view_projections=[1]*5,
            metric_positions=[(i/30,0,.02,0,0) for i in range(5)],
            ground_samples=[(i/30,0,y,0,5,0,30,d,0) for i,y in enumerate([25,40,40,40,26])])

    def test_airborne_extension_excluded(self):
        from analysis import planted_leg
        for d in (-1,1):
            scene=planted_leg(self.track(d),[(1/30,0,1,0,d)],30)[0]
            self.assertTrue(scene["landing"]["ahead"])
            self.assertEqual(scene["release"]["angle"],163)
            self.assertEqual(scene["release"]["time"],.1)

    def test_missing_takeoff(self):
        from analysis import planted_leg
        run=self.track()
        run.ground_samples[-1]=None
        self.assertIsNone(planted_leg(run,[(1/30,0,1,0,1)],30)[0]["release"])
        self.assertFalse(planted_leg(run,[(1/30,0,1,0,1)],10))


class SupportMotionTest(unittest.TestCase):
    def test_visible_push(self):
        from analysis import push_motion
        for sign in [-1,1]:
            rows=[(i*.04,150,y,None,sign*i*15,1,.02) for i,y in enumerate([20,25,22])]
            self.assertEqual(push_motion(rows,50),dict(travel=60,ms=80,rebound=6))

    def test_unstable_foot(self):
        from analysis import push_motion
        rows=[(i*.04,150,20,None,i*15,i*10,.02) for i in range(3)]
        self.assertIsNone(push_motion(rows,50))
        self.assertIsNone(push_motion(rows[:2],50))


class RhythmTest(unittest.TestCase):
    def track(self):
        joints=np.zeros((24,33,2))
        joints[:,27,0]=[8,20,30,20,8,0]*4
        return SimpleNamespace(times=np.arange(24)/30,joints=joints,
            positions=[(0,0,25,0,.15)]*24,view_projections=[1]*24,
            metric_positions=[(i/30,i*10,.03,1,0) for i in range(24)])

    def test_label_flips(self):
        from analysis import rhythm_step
        run=self.track()
        r=rhythm_step(run,30)
        self.assertEqual((r["count"],r["value"]),(3,1.8))
        run.joints[::2,[27,28]]=run.joints[::2,[28,27]]
        self.assertEqual(rhythm_step(run,30),r)

    def test_rotation_does_not_multiply_distance(self):
        from analysis import rhythm_step
        run=self.track()
        run.view_projections=[.81]*24
        self.assertEqual(rhythm_step(run,30)["value"],1.8)

    def test_no_false_rhythm(self):
        from analysis import rhythm_step
        run=self.track()
        run.view_projections=[.3]*24
        self.assertIsNone(rhythm_step(run,30))
        run=self.track()
        run.metric_positions=[(t,x,k,d,i//6) for i,(t,x,k,d,c) in enumerate(run.metric_positions)]
        self.assertIsNone(rhythm_step(run,30))

    def test_support_requires_visible_contact(self):
        from analysis import support_review
        run=self.track()
        self.assertFalse(support_review(run,[],30))
        run.view_projections=[None]*24
        self.assertFalse(support_review(run,[(.2,0,6,0,1)],30))


class RecoveryTest(unittest.TestCase):
    def test_cycle_and_camera_cut(self):
        from analysis import cycle_step
        m=[(i/25,10*i,.025,x,0) for i,x in enumerate([.5,.8,1,.7,.2,-.2,-.6,-.9,-1,-.7])]
        p=[(0,0,24,0,.2)]*len(m)
        self.assertEqual(cycle_step(m,p,[1]*10,25)["value"],1.5)
        self.assertIsNone(cycle_step(m,p,[.35]*10,25))
        self.assertIsNone(cycle_step([(t,0,k,x,c) for t,_,k,x,c in m],p,[1]*10,25))
        m[-2]=(*m[-2][:4],1)
        self.assertIsNone(cycle_step(m,p,[1]*10,25))

    def test_recover_target(self):
        from analysis import matches_target
        point=np.array([50,50])
        tr=SimpleNamespace(last=(point,25,None),color=np.zeros(3))
        self.assertTrue(matches_target(tr,tr,point+3))
        self.assertFalse(matches_target(tr,tr,point+30))
        other=SimpleNamespace(last=tr.last,color=np.full(3,100))
        self.assertFalse(matches_target(other,tr,point))


class StartTest(unittest.TestCase):
    def test_windows(self):
        from analysis import start_analysis
        samples = [(i/10,a) for i,a in enumerate([50,51,49,80,50,38,38,38,38,38,25,25,25,25,25,10])]
        report = start_analysis(samples)
        self.assertEqual([w['angle'] for w in report['windows']], [50,38,25])
        self.assertIn('25°',report['message'])

    def test_missing_launch(self):
        from analysis import start_analysis
        report = start_analysis([(0,45),(.5,42),(.65,42),(.85,43),(1.5,12)])
        self.assertEqual(len(report['windows']),1)
        self.assertIn('真横',report['message'])


def pose(x):
    points = [SimpleNamespace(x=x,y=.5,visibility=1) for i in range(33)]
    for i in [11,12]:
        points[i].y = .35
    for i in [23,24]:
        points[i].y = .65
    return points


class Tests(unittest.TestCase):
    def test_same_clip_selected_runners(self):
        from io import BytesIO
        from unittest.mock import patch
        from analysis import NoRunnerDetected
        with patch("analysis.analyze_video",side_effect=NoRunnerDetected("追跡できませんでした")) as analyze:
            response=app.test_client().post("/analyze",data={"videos":(BytesIO(b"test"),"test.mp4"),
                "analysis_kind":"same","target0":".4,.5;.7,.6"})
        self.assertEqual(response.status_code,200)
        self.assertEqual([call.kwargs["target"] for call in analyze.call_args_list],[(.4,.5),(.7,.6)])

    def test_retry_requires_matching_runner(self):
        from unittest.mock import patch
        from analysis import check_side_window
        points=np.zeros((33,2),dtype=int)
        points[23:25,1]=30
        run=SimpleNamespace(times=[i/20 for i in range(40)],joints=[points]*40)
        candidate=dict(directional={"left_to_right":1.5},direction_method={},contacts={},
                       auto_stride=None,stride_disagreement=False,stride_reason="",side_reference={},
                       model_height=1.6)
        entry={}
        with patch("analysis.analyze_video",return_value=[(candidate,run)]):
            self.assertTrue(check_side_window(run,entry,"test",0,0,20,None,1000,None))
        self.assertTrue(entry["stride_uncertain"])
        other=SimpleNamespace(times=run.times,joints=[points+100]*40)
        with patch("analysis.analyze_video",return_value=[(candidate,other)]):
            self.assertFalse(check_side_window(run,{},"test",0,0,20,None,1000,None))

    def test_tracking_failure_retries_with_higher_resolution(self):
        from io import BytesIO
        from unittest.mock import patch
        from analysis import NoRunnerDetected
        with patch("analysis.analyze_video",side_effect=NoRunnerDetected("追跡できませんでした")) as analyze:
            response=app.test_client().post("/analyze",data={"videos":(BytesIO(b"test"),"test.mp4")})
        self.assertEqual(response.status_code,200)
        self.assertEqual(analyze.call_count,2)
        self.assertTrue(analyze.call_args.kwargs["high_res"])
    def test_only_explicit_comparison_modes_render_comparison(self):
        from flask import render_template
        for mode in ('analysis','same','two','',None):
            data={'analysis_kind':mode} if mode else {}
            with self.subTest(mode=mode), app.test_request_context('/analyze',method='POST',data=data):
                html=render_template('result.html',results=[dict(name='sample.mp4',error='解析できません。')])
                self.assertEqual('id="comparison"' in html,mode in ('same','two'))
                self.assertIn('解析できません。',html)

    def test_track(self):
        frame = np.zeros((200,200,3),np.uint8)
        t = Tracker(np.array([.75,.5]))
        a,b = pose(.25),pose(.75)
        self.assertIs(t.select([a,b],frame)[0],b)
        self.assertIs(t.select([b,a],frame)[0],b)
        self.assertIsNone(t.select([a],frame))
        self.assertIsNone(t.select([b],frame))

    def test_overlap(self):
        t = Tracker(np.array([.5,.5]))
        self.assertIsNone(t.select([pose(.48),pose(.52)],np.zeros((200,200,3))))

    def test_coach(self):
        self.assertIn('note',coaching([], 'side',20,15))
        self.assertIn('note',coaching([[90,90]]*20, 'side',20,15))
        self.assertIn('左脚',coaching([[80,80],[110,150]]*10,'side',20,15)['focus'])
        self.assertIn('加速',coaching([[80,80],[150,150]]*10,'accel',20,15)['focus'])

    def test_gap_and_duplicate(self):
        from analysis import track_frame
        runs = []
        for i in range(40):
            x = .2+i*.01
            people = [] if 10<=i<15 else [pose(x)]
            if i==20:
                people.append(pose(x+.003))
            track_frame(runs,people,np.zeros((200,200,3),np.uint8),i/20,True)
        self.assertEqual(len(runs),1)
        self.assertEqual(len(runs[0].times),35)
        self.assertEqual(runs[0].summary('side',20)['duration'],2)

    def test_distinct_runner_after_gap(self):
        from analysis import track_frame
        runs = []
        frame = np.zeros((200,200,3),np.uint8)
        track_frame(runs,[pose(.3)],frame,0,True)
        track_frame(runs,[],frame,.1,True)
        track_frame(runs,[pose(.3)],frame+255,.2,True)
        self.assertEqual(len(runs),2)

    def test_single_runner_camera_jump(self):
        from analysis import track_frame
        runs=[]
        frame=np.zeros((200,200,3),np.uint8)
        track_frame(runs,[pose(.25)],frame,0,True)
        track_frame(runs,[pose(.50)],frame,1/30,True)
        self.assertEqual(len(runs),1)
        self.assertEqual(len(runs[0].times),2)

    def test_issue_reports_what_was_seen(self):
        from analysis import form_issue,feedback
        tips=feedback([5]*20,[i/20 for i in range(20)],20,'side',{})
        self.assertIn('特定できません',form_issue([],[],tips)['text'])
        steps=[dict(landing=dict(ahead=x>35,offset=x,time=i)) for i,x in enumerate([55,70,5])]
        issue=form_issue(steps,[],tips)
        self.assertIn('3歩のうち2歩',issue['text'])
        self.assertEqual(issue['at'],1)
        evidence=dict(text='左右差',at=.3)
        self.assertEqual(form_issue([],[dict(evidence=evidence)],tips),evidence)

    def test_feedback(self):
        from analysis import feedback
        times = [i/20 for i in range(40)]
        angles = [5,6]*10+[3,19]*10
        tips = feedback(angles,times,20,'side',{})
        self.assertEqual((tips['at'],tips['check']),(0,1))
        self.assertIn('16.0°',tips['goal'])
        self.assertIsNone(feedback(angles,times,20,'accel',{})['check'])
        self.assertIsNone(feedback(angles,[i*.25 for i in range(40)],20,'side',{}))

    def test_reconnect_after_longer_gap(self):
        from analysis import track_frame
        runs = []
        frame = np.zeros((200,200,3),np.uint8)
        track_frame(runs,[pose(.3)],frame,0,True)
        track_frame(runs,[],frame,.8,True)
        track_frame(runs,[pose(.31)],frame,1.1,True)
        self.assertEqual(len(runs),1)
        self.assertEqual(len(runs[0].times),2)

    def test_step_estimate(self):
        from analysis import estimate_steps
        times = np.arange(120)/30
        samples = np.sin(2*np.pi*1.8*times)
        result = estimate_steps(times,samples,30)
        self.assertIsNotNone(result)
        self.assertGreaterEqual(result['count'],10)
        self.assertIsNone(estimate_steps(times,[0]*120,30))
        self.assertIsNone(estimate_steps(times,[None]*120,30))

    def test_posture_feedback(self):
        from analysis import posture_feedback
        self.assertEqual(posture_feedback([(12,.2)]*20,True,"accel")["label"],"前傾を保てています")
        self.assertEqual(posture_feedback([(-12,-.2)]*20,True,"side")["label"],"前傾を保てています")
        self.assertEqual(posture_feedback([(0,.2)]*20,True,"side")["label"],"上体はほぼ直立")
        self.assertEqual(posture_feedback([(12,.2)]*20,False,"")["label"],"判定保留")

    def test_technique_advice(self):
        from analysis import technique_advice, choose_training
        result=technique_advice([],[],15,"",{"message":"判定保留"})
        self.assertEqual([r["title"] for r in result],["まずは走りの基本を確認"])
        self.assertIn("一般的",result[0]["observation"])
        self.assertTrue(all(r["amount"] and r["muscles"] and r["check"] for r in result))
        posture={"label":"前傾を保てています","message":"安定"}
        reach=choose_training(.8,.1,None,"side",posture,True)
        rhythm=choose_training(.1,.4,None,"side",posture,True)
        self.assertEqual(reach[0]["running"]["distance"],20)
        self.assertNotEqual(reach[0]["running"]["sets"],rhythm[0]["running"]["sets"])
        self.assertTrue(reach[0]["running"]["rest"])
        asymmetry=choose_training(.1,.1,25,"side",posture,True)
        self.assertEqual(reach[0]["title"],"接地・足を戻す")
        self.assertEqual(rhythm[0]["title"],"脚の切り替え・リズム")
        self.assertEqual(asymmetry[0]["title"],"左右の脚の動き")
        self.assertEqual(len({reach[0]["drill"],rhythm[0]["drill"],asymmetry[0]["drill"]}),3)
        arm=choose_training(.1,.1,None,"side",posture,True,.4)
        self.assertEqual(arm[0]["title"],"腕と脚の連動")
        for plan in [reach[0],rhythm[0],asymmetry[0],arm[0]]:
            self.assertEqual(len(plan["practice_steps"]),3)
            self.assertTrue(plan["why"] and plan["transfer"] and plan["avoid"])
        elbows=[(i/20,160,95) for i in range(30)]
        result=technique_advice([],[],20,"side",posture,elbow_samples=elbows)
        self.assertEqual(result[0]["title"],"腕振り・肘の動き")
        self.assertIn("100%",result[0]["evidence"]["text"])
        self.assertIsNotNone(result[0]["evidence"]["at"])

    def test_background_pan(self):
        import cv2
        from analysis import background_shift
        rng=np.random.default_rng(45)
        before=rng.integers(0,256,(240,320),dtype=np.uint8)
        after=cv2.warpAffine(before,np.float32([[1,0,32],[0,1,6]]),(320,240))
        shift=background_shift(before,after,np.full(before.shape,255,np.uint8))
        self.assertIsNotNone(shift)
        self.assertTrue(np.allclose(shift,[32,6],atol=3))
        empty=np.zeros_like(before)
        self.assertIsNone(background_shift(empty,empty,np.full(empty.shape,255,np.uint8)))

    def test_model_height_scale(self):
        from analysis import model_height_sample, estimate_model_height
        points=[SimpleNamespace(x=0.,y=0.,z=0.,visibility=1) for _ in range(33)]
        for i,x,y in [(7,-.075,-.75),(8,.075,-.75),(11,-.17,-.5),(12,.17,-.5),
                      (23,-.1,0),(24,.1,0),(25,-.1,.38),(26,.1,.38),
                      (27,-.1,.76),(28,.1,.76),(29,-.1,.82),(30,.1,.82)]:
            points[i].x=x;points[i].y=y
        sample=model_height_sample(points,points)
        self.assertAlmostEqual(sample,1.67,places=1)
        self.assertIsNotNone(estimate_model_height([sample]*8))
        self.assertIsNone(estimate_model_height([sample]))
        self.assertIsNone(estimate_model_height([1,1,1,2,2,2]))

    def test_stance_stride(self):
        from analysis import stance_stride, approximate_directional_steps
        samples = []
        for i in range(120):
            t=i/30
            phase=t*2*np.pi*1.5
            x=80*np.sin(phase)
            y=100 if np.cos(phase)<0 else 70
            samples.append((t,x,y,-x,170-y,.01,50,.2))
        self.assertIsNotNone(stance_stride(samples,30))
        self.assertIsNone(stance_stride([(t,0,y,0,z,s,q,f) for t,x,y,v,z,s,q,f in samples],30))
        result=approximate_directional_steps(samples,30)
        self.assertEqual(result,{"left_to_right":1.8,"right_to_left":1.8})
        self.assertEqual(approximate_directional_steps(samples[:10],30),{})

    def test_automatic_stride(self):
        from analysis import automatic_stride
        samples = [(i/30, i/30*400, .01, np.sin(i/30*2*np.pi*1.5), 0)
                   for i in range(120)]
        self.assertAlmostEqual(automatic_stride(samples,30),1.3,places=1)
        self.assertIsNone(automatic_stride([(t,0,k,a,c) for t,x,k,a,c in samples],30))
        self.assertIsNone(automatic_stride([(t,x,k,a,i) for i,(t,x,k,a,c) in enumerate(samples)],30))

    def test_numbers(self):
        from analysis import track_frame
        runs = []
        for i in range(20):
            frame = np.zeros((200,200,3),np.uint8)
            pair = [pose(.25),pose(.75)]
            track_frame(runs,pair if i%2 else pair[::-1],frame,i/20,True)
        self.assertEqual([r.number for r in runs],[1,2])
        self.assertEqual([len(r.joints) for r in runs],[20,20])
        self.assertEqual([r.positions[-1][0] for r in runs],[50,150])

    def test_late_entry_keeps_video_start(self):
        import cv2, time, tempfile
        from pathlib import Path
        from unittest.mock import patch
        from analysis import analyze_video
        for fps in (30,60):
            with self.subTest(fps=fps), tempfile.TemporaryDirectory() as folder:
                src = str(Path(folder)/"test.mp4")
                dst = str(Path(folder)/"out.mp4")
                frames=int(fps*1.5)
                writer = cv2.VideoWriter(src,cv2.VideoWriter_fourcc(*"mp4v"),fps,(200,200))
                for _ in range(frames):
                    writer.write(np.zeros((200,200,3),np.uint8))
                writer.release()
                with patch("analysis.vision.PoseLandmarker.create_from_options") as create:
                    detector = create.return_value.__enter__.return_value
                    detector.detect_for_video.side_effect = lambda img,t: SimpleNamespace(
                        pose_landmarks=[pose(.25)] + ([pose(.75)] if t>=1000 else []))
                    result = analyze_video(src,dst,None,0,None,time.monotonic()+20)
                self.assertEqual(len(result["runners"]),2)
                video=cv2.VideoCapture(dst)
                self.assertEqual(video.get(cv2.CAP_PROP_FRAME_COUNT),frames)
                video.release()

    def test_trim_interval_only_processes_selected_frames(self):
        import cv2, time, tempfile
        from pathlib import Path
        from unittest.mock import patch
        from analysis import analyze_video
        with tempfile.TemporaryDirectory() as folder:
            src=str(Path(folder)/"input.mp4")
            dst=str(Path(folder)/"output.mp4")
            writer=cv2.VideoWriter(src,cv2.VideoWriter_fourcc(*"mp4v"),30,(200,200))
            for i in range(60):
                writer.write(np.full((200,200,3),i*3,np.uint8))
            writer.release()
            with patch("analysis.vision.PoseLandmarker.create_from_options") as create:
                detector=create.return_value.__enter__.return_value
                detector.detect_for_video.return_value=SimpleNamespace(pose_landmarks=[pose(.25)])
                result=analyze_video(src,dst,None,.5,None,time.monotonic()+20,end=1.2)
                self.assertEqual(detector.detect_for_video.call_count,21)
            self.assertEqual(result["runners"][0]["start"],0)
            video=cv2.VideoCapture(dst)
            self.assertEqual(video.get(cv2.CAP_PROP_FRAME_COUNT),21)
            ok,frame=video.read()
            self.assertTrue(ok)
            self.assertAlmostEqual(float(frame[0,0].mean()),45,delta=7)
            video.release()

    def test_zoom_region_is_used_in_analysis_and_output(self):
        import cv2, time, tempfile
        from pathlib import Path
        from unittest.mock import patch
        from analysis import analyze_video
        with tempfile.TemporaryDirectory() as folder:
            src=str(Path(folder)/"input.mp4")
            dst=str(Path(folder)/"output.mp4")
            writer=cv2.VideoWriter(src,cv2.VideoWriter_fourcc(*"mp4v"),30,(200,200))
            for _ in range(30):
                writer.write(np.zeros((200,200,3),np.uint8))
            writer.release()
            with patch("analysis.vision.PoseLandmarker.create_from_options") as create:
                detector=create.return_value.__enter__.return_value
                detector.detect_for_video.return_value=SimpleNamespace(pose_landmarks=[pose(.5)])
                result=analyze_video(src,dst,None,0,None,time.monotonic()+20,region=(.7,.5))
            self.assertEqual(len(result["runners"]),1)
            video=cv2.VideoCapture(dst)
            self.assertEqual(video.get(cv2.CAP_PROP_FRAME_WIDTH),120)
            self.assertEqual(video.get(cv2.CAP_PROP_FRAME_HEIGHT),120)
            video.release()

    def test_directional_steps(self):
        from analysis import directional_steps, instant_foot_width, stride_reason, integrated_contact_distances, directional_disagreement
        feet,positions=[],[]
        for i in range(70):
            t=i/20
            left=(i//6)%2==0
            feet.append((t,0,100 if left else 70,0,70 if left else 100,.02,50,.2))
            positions.append((t,i*5,.02,0,0))
        result=directional_steps(feet,positions,20)
        self.assertAlmostEqual(result["left_to_right"],.6)
        self.assertAlmostEqual(result["right_to_left"],.6)
        self.assertEqual(directional_steps(feet,[(t,x,k,a,i) for i,(t,x,k,a,c) in enumerate(positions)],20),{})
        self.assertEqual(directional_steps(feet[:16],positions[:16],20,min_intervals=1),{"right_to_left":.6})
        self.assertEqual(instant_foot_width([None,(2.0,-.3,.7,.5,.7,1,.4,.2)]),
                         {"left_to_right":{"value":.8,"time":2.0}})
        self.assertEqual(instant_foot_width([None]),{})
        self.assertIn("両足",stride_reason([],[],15,True,{}))
        self.assertEqual(integrated_contact_distances(feet,positions,20),{"left_to_right":.6,"right_to_left":.6})
        self.assertTrue(directional_disagreement({"left_to_right":1.2,"right_to_left":.6}))
        self.assertFalse(directional_disagreement({"left_to_right":1.1,"right_to_left":1.2}))

    def test_single_direction_consensus(self):
        from analysis import agreeing_step_estimates
        self.assertEqual(agreeing_step_estimates(
            {"left_to_right":2.0,"right_to_left":.6},
            {"left_to_right":2.1,"right_to_left":1.8}),{"left_to_right":2.05})
        self.assertEqual(agreeing_step_estimates({"left_to_right":2.0},{}),{})

    def test_confirmed_ground_contacts(self):
        from analysis import confirmed_contact_distances
        feet,positions=[],[]
        for i in range(50):
            t=i/20
            step,phase=divmod(i,5)
            pelvis=i*15
            left=step%2==0
            # Two frames of stationary contact, then the foot starts moving again.
            planted=step*75+(0 if phase<2 else (phase-1)*18)
            other=pelvis+30
            lx,rx=(planted,other) if left else (other,planted)
            feet.append((t,lx-pelvis,100 if left else 70,rx-pelvis,70 if left else 100,.02,50,.2,0))
            positions.append((t,pelvis,.02,0,0))
        result=confirmed_contact_distances(feet,positions,20)
        self.assertEqual({k:v["value"] for k,v in result.items()},
                         {"left_to_right":1.5,"right_to_left":1.5})
        self.assertGreaterEqual(result["left_to_right"]["count"],2)
        partial=confirmed_contact_distances(feet[:7],positions[:7],20)
        self.assertEqual(set(partial),{"left_to_right"})
        self.assertEqual(partial["left_to_right"]["value"],1.5)
        self.assertEqual(partial["left_to_right"]["count"],1)
        self.assertEqual(partial["left_to_right"]["start"],0)
        self.assertEqual(partial["left_to_right"]["end"],.25)
        projected=confirmed_contact_distances(feet[:7],positions[:7],20,projections=[.92]*7)
        self.assertAlmostEqual(projected["left_to_right"]["value"],1.63,places=2)
        self.assertEqual(confirmed_contact_distances(feet[:7],positions[:7],20,projections=[.65]*7),{})
        self.assertEqual(confirmed_contact_distances(feet[:7],positions[:7],20,projections=[None]*7),{})
        self.assertEqual(confirmed_contact_distances(feet[:7],positions[:7],20,projections=[.95,.95,.60,.95,.95,.95,.95]),{})
        self.assertEqual(confirmed_contact_distances(feet[:6],positions[:6],20),{})
        missed=feet[:5]+[None]*5+feet[10:17]
        after_gap=confirmed_contact_distances(missed,positions[:17],20)
        self.assertEqual(after_gap["left_to_right"]["value"],1.5)
        self.assertEqual(after_gap["left_to_right"]["start"],.5)
        # The same contact pattern cannot imply 2.7m in a sixth of a second.
        fast_feet=[(t/1.5,lx*1.8,ly,rx*1.8,ry,s,torso,fwd,y)
                   for t,lx,ly,rx,ry,s,torso,fwd,y in feet]
        fast_positions=[(t/1.5,x*1.8,s,a,c) for t,x,s,a,c in positions]
        self.assertEqual(confirmed_contact_distances(fast_feet,fast_positions,30),{})
        # A foot moving vertically is not a stationary ground contact.
        airborne=[sample[:-1]+(i*20,) for i,sample in enumerate(feet)]
        self.assertEqual(confirmed_contact_distances(airborne,positions,20),{})
        # A brief side view should still be usable inside a mostly oblique clip.
        from analysis import Run
        run=Run(1,(.5,.5),0)
        run.times=[sample[0] for sample in feet]
        run.angles=[10]*len(feet)
        run.positions=[(0,0,50,.2,.4 if i<7 else .9) for i in range(len(feet))]
        run.ground_samples=feet[:7]+[None]*(len(feet)-7)
        run.metric_positions=positions
        self.assertEqual(run.summary(None,20)["directional"],{"left_to_right":1.5})
        run.view_projections=[None]*len(feet)
        recovered=run.summary(None,20)
        self.assertEqual(recovered["directional"],{"left_to_right":1.5})
        self.assertTrue(recovered["contacts"]["left_to_right"]["unadjusted"])
        self.assertTrue(recovered["stride_uncertain"])
        run.view_projections=[]
        self.assertEqual(run.summary("other",20)["directional"],{})
        from unittest.mock import patch
        with patch("analysis.integrated_contact_distances",return_value={"left_to_right":.6,"right_to_left":1.8}), \
             patch("analysis.confirmed_contact_distances",return_value={"right_to_left":{"value":1.8,"count":2}}):
            result=run.summary(None,20)
        self.assertEqual(result["directional"],{"right_to_left":1.8})
        self.assertTrue(result["stride_uncertain"])
        self.assertIsNone(result["auto_stride"])
        self.assertEqual(confirmed_contact_distances(feet,[(t,x,k,a,i) for i,(t,x,k,a,c) in enumerate(positions)],20),{})
        self.assertEqual(confirmed_contact_distances(feet,[None]*len(positions),20),{})

    def test_synced_account(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            app.config["SYNC_TEST_DATABASE"]=str(Path(folder)/"sync.sqlite3")
            try:
                a,b,c=app.test_client(),app.test_client(),app.test_client()
                registration=a.post("/account/register",json={"nickname":"Runner"})
                self.assertEqual(registration.status_code,200)
                code=registration.json["code"]
                self.assertEqual(b.post("/account/login",json={"code":code}).status_code,200)
                record={"stride":1.2,"left":1.1,"right":1.3,"leftMeasured":True,"strideUncertain":True,"distance":100,"seconds":13.5,
                        "method":"手動計測","posture":"前傾が見られます"}
                self.assertEqual(a.post("/account/runs",json=record).status_code,200)
                self.assertEqual(b.get("/account/runs").json["records"][0]["stride"],1.2)
                self.assertTrue(b.get("/account/runs").json["records"][0]["leftMeasured"])
                self.assertTrue(b.get("/account/runs").json["records"][0]["strideUncertain"])
                self.assertEqual(c.get("/account/runs").status_code,401)
                c.post("/account/register",json={"nickname":"Other"})
                self.assertEqual(c.get("/account/runs").json["records"],[])
                uid=b.get("/account/runs").json["records"][0]["uid"]
                c.delete("/account/runs/"+uid)
                self.assertEqual(len(a.get("/account/runs").json["records"]),1)
                b.delete("/account/profile")
                self.assertEqual(a.get("/account/runs").status_code,401)
            finally:
                app.config.pop("SYNC_TEST_DATABASE",None)

    def test_opinions(self):
        c=app.test_client()
        valid=dict(page="結果",rating="良かった",topic="分析が役立った")
        for bad in [dict(valid,name="extra"),dict(valid,topic="free text"),None]:
            self.assertEqual(c.post("/feedback",json=bad).status_code,400)
        self.assertEqual(c.post("/feedback",json=valid).status_code,200)
        self.assertEqual(c.post("/feedback",json=valid).status_code,429)
        self.assertIn("/guide",c.get("/sitemap.xml").get_data(as_text=True))
        self.assertEqual(c.get("/guide").status_code,200)

    def test_indexnow_proof(self):
        from app import INDEXNOW_KEY
        client = app.test_client()
        response = client.get(f"/{INDEXNOW_KEY}.txt")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, "text/plain")
        self.assertEqual(response.get_data(as_text=True), INDEXNOW_KEY)
        self.assertEqual(client.get("/unrelated.txt").status_code, 404)

    def test_request(self):
        c=app.test_client()
        self.assertEqual(c.post("/analyze").status_code,400)
        for path in ("/","/sitemap.xml","/robots.txt"):
            self.assertEqual(c.get(path).status_code,200)
