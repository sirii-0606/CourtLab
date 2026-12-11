import React from 'react';
import { AbsoluteFill, Img, interpolate, spring, staticFile, useCurrentFrame, useVideoConfig } from 'remotion';
import { COLORS, StageBackdrop, TopBar } from '../components/Chrome';

const HIGHLIGHTS = [
  { metric: '132 Clips', label: 'Held-out evaluation gallery' },
  { metric: '128D', label: 'L2-normalized cosine space' },
  { metric: 'SAM 3D + DINOv3', label: 'Frozen pose & vision telemetry' },
  { metric: 'Zero Fabrication', label: 'Every overlay from real tensors' },
];

export const OutroScene: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const enter = spring({ frame, fps, config: { damping: 18 } });

  return (
    <AbsoluteFill>
      <StageBackdrop />
      <TopBar step="06" label="COURT LAB" />

      <div
        style={{
          position: 'absolute',
          inset: '115px 88px 115px 88px',
          display: 'grid',
          gridTemplateColumns: '1.1fr 0.9fr',
          gap: 56,
          alignItems: 'center',
          opacity: interpolate(enter, [0, 1], [0, 1]),
          transform: `translateY(${interpolate(enter, [0, 1], [20, 0])}px)`,
          fontFamily: 'Inter, system-ui, sans-serif',
        }}
      >
        <div>
          <h2
            style={{
              fontSize: 60,
              fontWeight: 800,
              color: COLORS.ink,
              margin: '0 0 20px 0',
              letterSpacing: '-0.03em',
              lineHeight: 1.08,
            }}
          >
            Transparent Tennis Analytics,{' '}
            <span style={{ color: COLORS.emeraldBright }}>Built to Inspect.</span>
          </h2>
          <p style={{ fontSize: 23, color: '#CBD5E1', lineHeight: 1.5, margin: '0 0 34px 0' }}>
            No synthetic heatmaps or guesswork—every skeleton, patch norm, court coordinate, and OOD distance comes straight from the pipeline.
          </p>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
            {HIGHLIGHTS.map((item) => (
              <div
                key={item.metric}
                style={{
                  padding: '18px 20px',
                  borderRadius: 16,
                  background: 'rgba(11, 35, 23, 0.9)',
                  border: `1px solid ${COLORS.border}`,
                }}
              >
                <div style={{ fontSize: 24, fontWeight: 800, color: COLORS.emeraldBright }}>{item.metric}</div>
                <div style={{ fontSize: 15, color: '#CBD5E1', marginTop: 4 }}>{item.label}</div>
              </div>
            ))}
          </div>

          <div
            style={{
              marginTop: 28,
              display: 'inline-block',
              padding: '12px 22px',
              borderRadius: 12,
              background: 'rgba(84, 0, 139, 0.3)',
              border: `1px solid ${COLORS.violetSoft}`,
              color: COLORS.ink,
              fontFamily: 'ui-monospace, monospace',
              fontSize: 17,
              fontWeight: 600,
            }}
          >
            github.com/sirii-0606/CourtLab
          </div>
        </div>

        <div
          style={{
            borderRadius: 22,
            overflow: 'hidden',
            border: `1.5px solid ${COLORS.border}`,
            background: '#FFFFFF',
            padding: 18,
            boxShadow: '0 28px 70px rgba(0, 0, 0, 0.55)',
          }}
        >
          <Img
            src={staticFile('assets/held-out-embeddings.png')}
            style={{ width: '100%', height: 470, objectFit: 'contain' }}
          />
        </div>
      </div>
    </AbsoluteFill>
  );
};
