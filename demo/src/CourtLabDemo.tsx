import React from 'react';
import { Audio } from '@remotion/media';
import { TransitionSeries, linearTiming } from '@remotion/transitions';
import { fade } from '@remotion/transitions/fade';
import { slide } from '@remotion/transitions/slide';
import { AbsoluteFill, Sequence, staticFile } from 'remotion';
import manifest from './voiceover-manifest.json';
import { CaptionBar } from './components/Chrome';
import { ArchitectureScene } from './scenes/ArchitectureScene';
import { EvaluationScene } from './scenes/EvaluationScene';
import { HookScene } from './scenes/HookScene';
import { OutroScene } from './scenes/OutroScene';
import { StudioBottomScene } from './scenes/StudioBottomScene';
import { StudioTopScene } from './scenes/StudioTopScene';

export const VIDEO_FPS = 30;
const TRANSITION_FRAMES = 12;
const PRE_ROLL_FRAMES = 9; // 0.30s visual lead-in
const TAIL_FRAMES = 24; // 0.80s tail absorbing transition overlap cleanly

const SCENE_COMPONENTS: Record<string, React.FC> = {
  hook: HookScene,
  architecture: ArchitectureScene,
  evaluation: EvaluationScene,
  studio_top: StudioTopScene,
  studio_bottom: StudioBottomScene,
  outro: OutroScene,
};

const sceneDurations = manifest.scenes.map((scene) => ({
  ...scene,
  audioFrames: Math.ceil(scene.durationSec * VIDEO_FPS),
  totalFrames: PRE_ROLL_FRAMES + Math.ceil(scene.durationSec * VIDEO_FPS) + TAIL_FRAMES,
}));

export const TOTAL_DURATION_FRAMES =
  sceneDurations.reduce((sum, s) => sum + s.totalFrames, 0) -
  (sceneDurations.length - 1) * TRANSITION_FRAMES;

export const CourtLabDemo: React.FC = () => {
  return (
    <AbsoluteFill style={{ backgroundColor: '#05130C' }}>
      <TransitionSeries>
        {sceneDurations.map((scene, index) => {
          const Component = SCENE_COMPONENTS[scene.id];
          const transitionPresentation =
            index % 2 === 0 ? fade() : slide({ direction: 'from-right' });

          return (
            <React.Fragment key={scene.id}>
              <TransitionSeries.Sequence durationInFrames={scene.totalFrames}>
                <AbsoluteFill>
                  <Component />
                  <Sequence from={PRE_ROLL_FRAMES} durationInFrames={scene.audioFrames + 12}>
                    <Audio src={staticFile(scene.audioFile)} />
                  </Sequence>
                  <CaptionBar
                    text={scene.text}
                    audioStartFrame={PRE_ROLL_FRAMES}
                    audioDurationFrames={scene.audioFrames}
                  />
                </AbsoluteFill>
              </TransitionSeries.Sequence>
              {index < sceneDurations.length - 1 && (
                <TransitionSeries.Transition
                  presentation={transitionPresentation as never}
                  timing={linearTiming({ durationInFrames: TRANSITION_FRAMES })}
                />
              )}
            </React.Fragment>
          );
        })}
      </TransitionSeries>
    </AbsoluteFill>
  );
};
