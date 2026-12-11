import React from 'react';
import { Composition } from 'remotion';
import { CourtLabDemo, TOTAL_DURATION_FRAMES, VIDEO_FPS } from './CourtLabDemo';

export const RemotionRoot: React.FC = () => {
  return (
    <Composition
      id="CourtLabDemo"
      component={CourtLabDemo}
      durationInFrames={TOTAL_DURATION_FRAMES}
      fps={VIDEO_FPS}
      width={1920}
      height={1080}
    />
  );
};
