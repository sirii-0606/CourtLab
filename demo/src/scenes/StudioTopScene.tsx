import React from 'react';
import { Video } from '@remotion/media';
import { AbsoluteFill, interpolate, spring, staticFile, useCurrentFrame, useVideoConfig } from 'remotion';
import { BrowserWindow, COLORS, StageBackdrop, TopBar } from '../components/Chrome';

export const StudioTopScene: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();

  const enter = spring({ frame, fps, config: { damping: 18 } });
  const splitFade = interpolate(frame, [durationInFrames * 0.48, durationInFrames * 0.58], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });
  const zoom = interpolate(frame, [0, durationInFrames], [1.0, 1.05], { extrapolateRight: 'clamp' });

  return (
    <AbsoluteFill>
      <StageBackdrop />
      <TopBar step="04" label="EXPLAINABILITY STUDIO" />

      <div
        style={{
          position: 'absolute',
          inset: '96px 0 90px 0',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          opacity: interpolate(enter, [0, 1], [0, 1]),
        }}
      >
        <div style={{ position: 'relative' }}>
          <div style={{ opacity: 1 - splitFade }}>
            <BrowserWindow
              src="assets/studio-top.png"
              title="Explainability Studio · Multi-Layer CV Canvas + DINOv3 Feature Explorer"
              scale={zoom}
              width={1480}
              height={870}
            />
          </div>
          <div style={{ position: 'absolute', inset: 0, opacity: splitFade }}>
            <BrowserWindow
              src="assets/studio-split.png"
              title="Explainability Studio · Raw | AI Split View"
              scale={zoom}
              width={1480}
              height={870}
            />
          </div>

          {/* Picture-in-picture original MP4 clip placed cleanly over left sidebar */}
          <div
            style={{
              position: 'absolute',
              left: -130,
              bottom: 70,
              width: 300,
              borderRadius: 14,
              overflow: 'hidden',
              border: `2px solid ${COLORS.cyan}`,
              boxShadow: '0 20px 50px rgba(0,0,0,0.7)',
              background: '#040D08',
            }}
          >
            <Video
              src={staticFile('assets/sample-upload.mp4')}
              loop
              muted
              objectFit="cover"
              style={{ width: '100%', aspectRatio: '16 / 9' }}
            />
            <div
              style={{
                padding: '6px 12px',
                fontSize: 12,
                fontFamily: 'ui-monospace, monospace',
                color: COLORS.cyan,
                background: 'rgba(5, 19, 12, 0.95)',
              }}
            >
              SOURCE STROKE · 25 FPS
            </div>
          </div>
        </div>
      </div>
    </AbsoluteFill>
  );
};
