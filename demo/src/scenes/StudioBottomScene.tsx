import React from 'react';
import { AbsoluteFill, interpolate, spring, useCurrentFrame, useVideoConfig } from 'remotion';
import { BrowserWindow, COLORS, StageBackdrop, TopBar } from '../components/Chrome';

export const StudioBottomScene: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();

  const enter = spring({ frame, fps, config: { damping: 18 } });
  const courtFade = interpolate(frame, [durationInFrames * 0.45, durationInFrames * 0.56], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });
  const zoom = interpolate(frame, [0, durationInFrames], [1.01, 1.06], { extrapolateRight: 'clamp' });

  return (
    <AbsoluteFill>
      <StageBackdrop />
      <TopBar step="05" label="KINEMATICS & TACTICAL COURT VIEW" />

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
          <div style={{ opacity: 1 - courtFade }}>
            <BrowserWindow
              src="assets/studio-timeline.png"
              title="Interactive Shot Timeline · MHR70 Wrist Velocity Curve (Peak 6.7 torso/s)"
              scale={zoom}
              width={1480}
              height={870}
            />
          </div>
          <div style={{ position: 'absolute', inset: 0, opacity: courtFade }}>
            <BrowserWindow
              src="assets/studio-court.png"
              title="Top-Down Tactical Court View · ITF 10.97m × 23.77m Homography (17/17 Locks)"
              scale={zoom}
              width={1480}
              height={870}
            />
          </div>

          <div
            style={{
              position: 'absolute',
              right: -24,
              top: 56,
              padding: '14px 20px',
              borderRadius: 14,
              background: 'rgba(5, 19, 12, 0.94)',
              border: `1.5px solid ${COLORS.violetSoft}`,
              boxShadow: '0 20px 50px rgba(0,0,0,0.6)',
              fontFamily: 'Inter, system-ui, sans-serif',
            }}
          >
            <div style={{ fontSize: 12, color: COLORS.violetSoft, fontWeight: 700, letterSpacing: '0.08em' }}>
              HOMOGRAPHY + KINEMATICS
            </div>
            <div style={{ fontSize: 18, fontWeight: 700, color: COLORS.ink, marginTop: 4 }}>
              {courtFade < 0.5 ? 'Peak Wrist Speed: 6.7 torso/s' : 'Court Travel: 8.79m · 17/17 Locks'}
            </div>
          </div>
        </div>
      </div>
    </AbsoluteFill>
  );
};
