import React from 'react';
import { AbsoluteFill, interpolate, spring, useCurrentFrame, useVideoConfig } from 'remotion';
import { BrowserWindow, COLORS, StageBackdrop, TopBar } from '../components/Chrome';

export const EvaluationScene: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();

  const enter = spring({ frame, fps, config: { damping: 18 } });
  const zoomScale = interpolate(frame, [0, durationInFrames * 0.55, durationInFrames], [1.0, 1.07, 1.03], {
    extrapolateRight: 'clamp',
  });
  const panX = interpolate(frame, [0, durationInFrames * 0.5, durationInFrames], [0, -28, 12], {
    extrapolateRight: 'clamp',
  });
  const swapProgress = interpolate(frame, [durationInFrames * 0.52, durationInFrames * 0.62], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });

  return (
    <AbsoluteFill>
      <StageBackdrop />
      <TopBar step="03" label="HELD-OUT EVALUATION & PLACEMENT" />

      <div
        style={{
          position: 'absolute',
          inset: '96px 0 90px 0',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          opacity: interpolate(enter, [0, 1], [0, 1]),
          transform: `scale(${interpolate(enter, [0, 1], [0.97, 1])})`,
        }}
      >
        <div style={{ position: 'relative' }}>
          <div style={{ opacity: 1 - swapProgress }}>
            <BrowserWindow
              src="assets/eval-overview.png"
              title="Court Lab · Held-Out Evaluation (132 Clips · UMAP + 128D OOD)"
              scale={zoomScale}
              translateX={panX}
              width={1480}
              height={870}
            />
          </div>
          <div style={{ position: 'absolute', inset: 0, opacity: swapProgress }}>
            <BrowserWindow
              src="assets/placement-result.png"
              title="Court Lab · Single-Clip Placement Result (NOT_GOOD_SHOT · 91.7%)"
              scale={1.03}
              width={1480}
              height={870}
            />
          </div>

          {/* Floating stat badge */}
          <div
            style={{
              position: 'absolute',
              right: -28,
              bottom: 36,
              padding: '16px 22px',
              borderRadius: 16,
              background: 'rgba(5, 19, 12, 0.94)',
              border: `1.5px solid ${COLORS.emeraldBright}`,
              boxShadow: '0 20px 50px rgba(0,0,0,0.6)',
              fontFamily: 'Inter, system-ui, sans-serif',
            }}
          >
            <div style={{ fontSize: 12, color: COLORS.emeraldBright, fontWeight: 700, letterSpacing: '0.08em' }}>
              EXACT METRIC DECISION
            </div>
            <div style={{ fontSize: 20, fontWeight: 700, color: COLORS.ink, marginTop: 4 }}>
              {swapProgress < 0.5 ? '132 Held-Out Clips · k-NN OOD Guard' : 'P(not_good) = 91.7% · OOD 0.067 / 0.355'}
            </div>
          </div>
        </div>
      </div>
    </AbsoluteFill>
  );
};
