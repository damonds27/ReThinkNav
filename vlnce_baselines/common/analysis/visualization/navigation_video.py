"""Encode synchronized decision observations and poses on a navmesh slice."""
import json
import math
from pathlib import Path
import textwrap

import cv2
import numpy as np


def write_video(panel, eid, grid, lower, upper, output, args, project, navmesh):
    run = Path(args.logs_dir) / 'experiment_artifacts' / panel['experiment'] / panel['run']
    cache, = run.glob('cache/*/{}_position.json'.format(eid))
    poses = json.loads(cache.read_text())
    if not poses or [p['step'] for p in poses] != list(range(len(poses))):
        raise ValueError('Incomplete decision history')
    def pixels(points):
        coords = project(points, grid, lower, upper)
        return np.rint(coords).astype(np.int32)
    path = pixels([p['position'] for p in poses])
    gt = pixels(panel['gt'])
    start, goal = pixels([panel['start'], panel['goal']])
    if np.linalg.norm(np.array(poses[0]['position']) - panel['start']) > .25:
        raise ValueError('Decision history start mismatch')
    background = np.full((*grid.shape, 3), 55, np.uint8)
    background[grid == 1] = 235
    cv2.polylines(background, [gt], False, (40, 160, 40), 3)
    writer = cv2.VideoWriter(str(output / 'navigation.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (1024, 640))
    if not writer.isOpened():
        raise RuntimeError('MP4 encoder unavailable')
    images = []
    try:
        for i, pose in enumerate(poses):
            image = run / 'images' / str(eid) / str(i) / 'rgb.jpg'
            rgb = cv2.imread(str(image))
            if rgb is None:
                raise ValueError('Missing RGB: %s' % image)
            images.append(str(image.resolve()))
            view = background.copy()
            cv2.polylines(view, [path[:i+1]], False, (255,100,0), 4)
            for point, color in [(start,(0,210,210)), (goal,(0,0,255))]:
                cv2.circle(view, tuple(point), 6, color, -1)
            h = pose['heading']
            tip = path[i] + np.rint(14*np.array([-math.sin(h), -math.cos(h)])).astype(int)
            cv2.arrowedLine(view, tuple(path[i]), tuple(tip), (180,0,150), 4)
            frame = np.zeros((640,1024,3), np.uint8)
            for offset, pic in [(0,rgb),(512,view)]:
                height, width = pic.shape[:2]
                scale = 512/max(height,width)
                small = cv2.resize(pic,(max(1,round(width*scale)),max(1,round(height*scale))))
                y,x = (512-small.shape[0])//2, offset+(512-small.shape[1])//2
                frame[y:y+small.shape[0],x:x+small.shape[1]] = small
            lines = ['Episode %s | Step %d | start-floor map: GT green, decisions blue, start yellow, goal red' % (eid,i)]
            lines += textwrap.wrap(panel['instruction'], 110)
            if i == len(poses)-1:
                lines += textwrap.wrap('  '.join('%s %.3g' % item for item in panel['metrics'].items()),110)
            for n,line in enumerate(lines):
                cv2.putText(frame,line,(8,530+17*n),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
            writer.write(frame)
    finally:
        writer.release()
    source = output / 'sources.json'
    data = json.loads(source.read_text())
    data[0].update(rgb_frames=images, pose_cache=str(cache.resolve()), navmesh=str(navmesh.resolve()), fps=args.fps,
                   video_path_source='decision poses, not interpolated motion')
    source.write_text(json.dumps(data,indent=2))
