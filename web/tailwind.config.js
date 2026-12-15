/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        ink: {
          950: '#060D19',
          900: '#0A1526',
          800: '#11213A',
          700: '#1A3150',
          600: '#274469',
        },
        lab: {
          bg: '#F2F5F8',
          surface: '#FFFFFF',
          border: '#E2E8F0',
          muted: '#64748B',
        },
        accent: {
          teal: '#0E8F84',
          blue: '#2E5FD0',
          amber: '#D27A1F',
          red: '#D4455A',
          violet: '#6D5BD0',
        },
      },
      fontFamily: {
        sans: ['"Noto Sans KR"', 'Inter', '"Apple SD Gothic Neo"', '"Malgun Gothic"', 'sans-serif'],
        mono: ['"IBM Plex Mono"', 'ui-monospace', 'SFMono-Regular', 'Menlo', 'monospace'],
      },
      boxShadow: {
        card: '0 1px 2px rgba(15,23,42,0.04), 0 10px 28px -20px rgba(15,23,42,0.25)',
        lift: '0 2px 4px rgba(15,23,42,0.05), 0 18px 40px -22px rgba(15,23,42,0.35)',
      },
      keyframes: {
        fadeUp: {
          '0%': { opacity: '0', transform: 'translateY(6px)' },
          '100%': { opacity: '1', transform: 'translateY(0)' },
        },
        pulseSoft: {
          '0%, 100%': { opacity: '1' },
          '50%': { opacity: '0.45' },
        },
      },
      animation: {
        fadeUp: 'fadeUp 0.35s ease-out both',
        pulseSoft: 'pulseSoft 1.4s ease-in-out infinite',
      },
    },
  },
  plugins: [],
};
