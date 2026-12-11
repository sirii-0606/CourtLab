import React from 'react';
import { Video } from '@remotion/media';
import { AbsoluteFill, Img, interpolate, spring, staticFile, useCurrentFrame, useVideoConfig } from 'remotion';
import { COLORS, StageBackdrop, TopBar } from '../components/Chrome';

export const HookScene: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const titleIn = spring({ frame, fps, config: { damping: 18 } });
  const cardIn = spring({ frame: Math.max(0, frame - 10), fps, config: { damping: 18 } });
  const poseIn = spring({ frame: Math.max(0, frame - 26), fps, config: { damping: 18 } });

  return (
    <AbsoluteFill>
      <StageBackdrop />
      <TopBar step="01" label="THE PROBLEM" />

      <div
        style={{
          position: 'absolute',
          inset: '110px 72px 110px 72px',
          display: 'grid',
          gridTemplateColumns: '1.05fr 0.95fr',
          gap: 56,
          alignItems: 'center',
        }}
      >
        <div
          style={{
            opacity: interpolate(titleIn, [0, 1], [0, 1]),
            transform: `translateY(${interpolate(titleIn, [0, 1], [28, 0])}px)`,
            fontFamily: 'Inter, system-ui, sans-serif',
          }}
        >
          <div
            style={{
              display: 'inline-block',
              padding: '6px 14px',
              borderRadius: 999,
              background: 'rgba(16, 185, 129, 0.14)',
              border: `1px solid ${COLORS.border}`,
              color: COLORS.emeraldBright,
              fontSize: 15,
              fontWeight: 600,
              letterSpacing: '0.06em',
              textTransform: 'uppercase',
              marginBottom: 22,
            }}
          >
            Explainable Tennis Stroke Analysis
          </div>
          <h1
            style={{
              fontSize: 66,
              lineHeight: 1.06,
              fontWeight: 800,
              color: COLORS.ink,
              margin: '0 0 24px 0',
              letterSpacing: '-0.03em',
            }}
          >
            Mechanics Over Outcome.{' '}
            <span style={{ color: COLORS.emeraldBright }}>Zero Black Box.</span>
          </h1>
          <p
            style={{
              fontSize: 24,
              lineHeight: 1.5,
              color: '#CBD5E1',
              margin: '0 0 32px 0',
              maxWidth: 680,
            }}
          >
            Court Lab places any single-stroke MP4 inside a learned 128D reference space and exposes every pose mesh, patch norm, and cosine score behind the decision.
          </p>

          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12 }}>
            {[
              ['SAM 3D Body', COLORS.cyan],
              ['DINOv3 Spatial + CLS', COLORS.violetSoft],
              ['128D Unit Cosine + OOD', COLORS.emeraldBright],
            ].map(([label, dot]) => (
              <div
                key={label}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 10,
                  padding: '10px 16px',
                  borderRadius: 12,
                  background: 'rgba(11, 35, 23, 0.85)',
                  border: '1px solid rgba(255, 255, 255, 0.1)',
                  color: COLORS.ink,
                  fontSize: 16,
                  fontWeight: 600,
                }}
              >
                <span style={{ width: 9, height: 9, borderRadius: '50%', background: dot }} />
                {label}
              </div>
            ))}
          </div>
        </div>

        <div style={{ position: 'relative', display: 'flex', flexDirection: 'column', gap: 18, justifyContent: 'center' }}>
          <div
            style={{
              width: '100%',
              aspectRatio: '16 / 9',
              borderRadius: 20,
              overflow: 'hidden',
              border: '1px solid rgba(255,255,255,0.16)',
              boxShadow: '0 24px 60px rgba(0,0,0,0.55)',
              position: 'relative',
              opacity: interpolate(cardIn, [0, 1], [0, 1]),
              transform: `scale(${interpolate(cardIn, [0, 1], [0.95, 1])})`,
            }}
          >
            <Video
              src={staticFile('assets/sabalenka-zheng-2024.mp4')}
              loop
              muted
              objectFit="cover"
              style={{ width: '100%', height: '100%' }}
            />
            <div
              style={{
                position: 'absolute',
                top: 14,
                left: 14,
                padding: '6px 12px',
                borderRadius: 8,
                background: 'rgba(5, 19, 12, 0.8)',
                border: `1px solid ${COLORS.border}`,
                color: COLORS.ink,
                fontSize: 13,
                fontFamily: 'ui-monospace, monospace',
              }}
            >
              INPUT CLIP · sabalenka-zheng-2024.mp4
            </div>
          </div>

          <div
            style={{
              height: 225,
              display: 'grid',
              gridTemplateColumns: '1fr 1fr',
              gap: 18,
              opacity: interpolate(poseIn, [0, 1], [0, 1]),
              transform: `translateY(${interpolate(poseIn, [0, 1], [22, 0])}px)`,
            }}
          >
            {[
              ['assets/sabalenka-pose.jpg', 'SAM 3D Contact Mesh · Serve'],
              ['assets/alcaraz-pose.jpg', 'SAM 3D Contact Mesh · Groundstroke'],
            ].map(([src, caption]) => (
              <div
                key={src}
                style={{
                  borderRadius: 16,
                  overflow: 'hidden',
                  border: '1px solid rgba(34, 211, 238, 0.35)',
                  background: '#050D09',
                  position: 'relative',
                  boxShadow: '0 16px 40px rgba(0,0,0,0.45)',
                }}
              >
                <Img src={staticFile(src)} style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
                <div
                  style={{
                    position: 'absolute',
                    bottom: 10,
                    left: 10,
                    right: 10,
                    padding: '5px 10px',
                    borderRadius: 8,
                    background: 'rgba(5, 15, 10, 0.85)',
                    color: COLORS.cyan,
                    fontSize: 12,
                    fontFamily: 'ui-monospace, monospace',
                  }}
                >
                  {caption}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </AbsoluteFill>
  );
};
