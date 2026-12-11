import React from 'react';
import { AbsoluteFill, Img, interpolate, spring, staticFile, useCurrentFrame, useVideoConfig } from 'remotion';
import { COLORS, StageBackdrop, TopBar } from '../components/Chrome';

const STAGES = [
  { tag: '01 · TRACK', title: 'SSDLite Hitter Tracking', detail: 'Active motion + tiled crop search', color: COLORS.muted },
  { tag: '02 · POSE', title: 'Frozen SAM 3D Body', detail: 'MHR70 3D joints & body mesh', color: COLORS.cyan },
  { tag: '03 · VISION', title: 'Frozen DINOv3', detail: 'Mid-layer patch + final CLS', color: COLORS.violetSoft },
  { tag: '04 · PHASES', title: '4-Phase Alignment', detail: 'Prep · Load · Contact · Follow', color: COLORS.amber },
  { tag: '05 · SCORE', title: '128D Cosine Space', detail: 'Calibrated class + k-NN OOD', color: COLORS.emeraldBright },
];

const PHASES = [
  { file: 'assets/phase-00.jpg', label: 'PREP', frame: 'f0' },
  { file: 'assets/phase-05.jpg', label: 'LOAD', frame: 'f7' },
  { file: 'assets/phase-11.jpg', label: 'CONTACT', frame: 'f15' },
  { file: 'assets/phase-15.jpg', label: 'FOLLOW', frame: 'f23' },
];

export const ArchitectureScene: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  return (
    <AbsoluteFill>
      <StageBackdrop />
      <TopBar step="02" label="PIPELINE ARCHITECTURE" />

      <div
        style={{
          position: 'absolute',
          inset: '110px 68px 115px 68px',
          display: 'flex',
          flexDirection: 'column',
          justifyContent: 'space-between',
          fontFamily: 'Inter, system-ui, sans-serif',
        }}
      >
        <div>
          <h2 style={{ fontSize: 44, fontWeight: 800, color: COLORS.ink, margin: '0 0 10px 0', letterSpacing: '-0.025em' }}>
            Frozen Foundation Backbones. Lightweight Contrastive Head.
          </h2>
          <p style={{ fontSize: 20, color: '#CBD5E1', margin: 0 }}>
            Both SAM 3D Body and DINOv3 stay frozen—only the 128D projection head and out-of-fold calibrator are learned.
          </p>
        </div>

        {/* 5-step pipeline cards */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(5, 1fr)', gap: 18 }}>
          {STAGES.map((stage, i) => {
            const p = spring({ frame: Math.max(0, frame - i * 18), fps, config: { damping: 18 } });
            const active = frame >= i * 45;
            return (
              <div
                key={stage.tag}
                style={{
                  padding: '22px 20px',
                  borderRadius: 18,
                  background: active ? 'rgba(13, 40, 26, 0.95)' : 'rgba(11, 30, 20, 0.72)',
                  border: `1.5px solid ${active ? stage.color : 'rgba(255,255,255,0.1)'}`,
                  boxShadow: active ? `0 0 28px ${stage.color}25` : 'none',
                  opacity: interpolate(p, [0, 1], [0, 1]),
                  transform: `translateY(${interpolate(p, [0, 1], [20, 0])}px)`,
                }}
              >
                <div
                  style={{
                    fontSize: 13,
                    fontWeight: 700,
                    fontFamily: 'ui-monospace, monospace',
                    color: stage.color,
                    marginBottom: 10,
                  }}
                >
                  {stage.tag}
                </div>
                <div style={{ fontSize: 21, fontWeight: 700, color: COLORS.ink, marginBottom: 8 }}>{stage.title}</div>
                <div style={{ fontSize: 15, color: '#94A3B8', lineHeight: 1.4 }}>{stage.detail}</div>
              </div>
            );
          })}
        </div>

        {/* 4-phase aligned frames */}
        <div
          style={{
            padding: 20,
            borderRadius: 20,
            background: 'rgba(8, 24, 16, 0.85)',
            border: `1px solid ${COLORS.border}`,
          }}
        >
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              marginBottom: 14,
              fontSize: 15,
              color: '#CBD5E1',
            }}
          >
            <span style={{ fontWeight: 700, color: COLORS.ink }}>
              Aligned 4-Phase Stroke Extraction · Wimbledon Semifinal Sample
            </span>
            <span style={{ fontFamily: 'ui-monospace, monospace', color: COLORS.emeraldBright }}>
              StandardScaler → PCA (≤256D) → 128D L2-Normalized
            </span>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 16 }}>
            {PHASES.map((ph, i) => {
              const p = spring({ frame: Math.max(0, frame - 90 - i * 16), fps, config: { damping: 18 } });
              const isContact = ph.label === 'CONTACT';
              return (
                <div
                  key={ph.label}
                  style={{
                    borderRadius: 14,
                    overflow: 'hidden',
                    border: `2px solid ${isContact ? COLORS.violetSoft : 'rgba(255,255,255,0.12)'}`,
                    background: '#040D08',
                    opacity: interpolate(p, [0, 1], [0, 1]),
                    transform: `scale(${interpolate(p, [0, 1], [0.94, 1])})`,
                  }}
                >
                  <div style={{ height: 220, overflow: 'hidden' }}>
                    <Img src={staticFile(ph.file)} style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
                  </div>
                  <div
                    style={{
                      padding: '8px 14px',
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      fontFamily: 'ui-monospace, monospace',
                      fontSize: 14,
                    }}
                  >
                    <span style={{ color: isContact ? COLORS.violetSoft : COLORS.emeraldBright, fontWeight: 700 }}>
                      {ph.label}
                    </span>
                    <span style={{ color: COLORS.muted }}>{ph.frame}</span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </AbsoluteFill>
  );
};
