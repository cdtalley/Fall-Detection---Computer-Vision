# AI FallGuard Frontend Demo

A Next.js frontend for the fall detection system: live camera input, alert history and analytics charts.

## Features

### Modern Technology Stack
- **Next.js 14** with App Router
- **TypeScript** for type safety
- **Tailwind CSS** for styling
- **Framer Motion** for animations
- **Chart.js** for data visualization
- **Lucide React** for icons

### Interactive Demo
- **Real-time Camera Integration** - Live webcam feed with fall detection simulation
- **Privacy-Preserving Visualization** - Skeleton overlay without facial recognition
- **Live Metrics Dashboard** - FPS, latency, confidence, and pose status
- **Detection Status Indicators** - Real-time status updates (Normal, Risk, Fall)
- **Privacy Features Showcase** - Pose-only visualization and data-minimization messaging

### Advanced Analytics
- **Performance Charts** - Illustrative score/latency series for UI layout
- **Monitoring Focus Panels** - Design-goal panels for sensitivity priority and alert review
- **Alert History** - Real-time alert tracking and management
- **Interactive Visualizations** - Responsive charts with dark theme

### Design
- **Dark Theme** with gradient accents
- **Smooth Animations** and micro-interactions
- **Responsive Design** for all devices
- **Particle Background** with animated connections
- **Glass Morphism** effects and modern UI components

## Installation

1. **Navigate to the frontend directory:**
   ```bash
   cd frontend
   ```

2. **Install dependencies:**
   ```bash
   npm install
   ```

3. **Run the development server:**
   ```bash
   npm run dev
   ```

4. **Open your browser:**
   Navigate to [http://localhost:3000](http://localhost:3000)

## Usage

### Live Demo
1. Click "Start Camera" to begin the live demo
2. Allow camera permissions when prompted
3. Watch the real-time fall detection in action
4. Monitor metrics and detection status in the sidebar
5. Click "Stop Camera" to end the demo

### Analytics Dashboard
- View performance metrics and trends
- Explore healthcare compliance data
- Check alert history and system status
- Interact with responsive charts

### Navigation
- Use the navigation menu to explore different sections
- Smooth scrolling between sections
- Mobile-responsive navigation

## Design System

### Color Palette
- **Primary**: Blue gradients (#0ea5e9 to #0284c7)
- **Healthcare**: Green accents (#22c55e)
- **Warning**: Yellow highlights (#f59e0b)
- **Danger**: Red alerts (#ef4444)
- **Dark**: Rich dark theme (#0f172a to #1e293b)

### Typography
- **Font**: Inter (Google Fonts)
- **Weights**: 300, 400, 500, 600, 700, 800, 900
- **Monospace**: JetBrains Mono for code elements

### Components
- **Cards**: Glass morphism with backdrop blur
- **Buttons**: Gradient backgrounds with hover effects
- **Charts**: Dark theme with custom styling
- **Animations**: Framer Motion with spring physics

## Customization

### Styling
- Modify `tailwind.config.js` for theme customization
- Update `globals.css` for custom animations and components
- Adjust color schemes in the design system

### Components
- All components are modular and reusable
- Easy to extend with new features
- TypeScript interfaces for type safety

### Analytics
- Chart data can be connected to real backend APIs
- Customize chart types and configurations
- Add new metrics and visualizations

## Performance

### Optimization
- **Next.js Image Optimization** for fast loading
- **Code Splitting** for reduced bundle size
- **Lazy Loading** for better performance
- **Optimized Animations** with Framer Motion

### Browser Support
- **Modern Browsers**: Chrome, Firefox, Safari, Edge
- **Mobile**: iOS Safari, Chrome Mobile
- **Progressive Enhancement** for older browsers

## Privacy & Security

### Camera Access
- **Secure HTTPS** required for camera access
- **User Permission** required for webcam
- **No Data Storage** - all processing is real-time
- **Privacy-First** design with skeleton-only visualization

### Data Protection
- **No Personal Data** collected or stored
- **Anonymous Processing** - only movement patterns
- **Pose-only design principles** (not a certified compliance product)
- **Local Processing** - no data sent to servers

## Deployment

### Vercel (Recommended)
1. Connect your GitHub repository to Vercel
2. Deploy automatically on push to main branch
3. Custom domain configuration available

### Other Platforms
- **Netlify**: Compatible with Next.js
- **AWS Amplify**: Full-stack deployment
- **Docker**: Containerized deployment

### Environment Variables
```env
NEXT_PUBLIC_API_URL=your_api_url
NEXT_PUBLIC_ANALYTICS_ID=your_analytics_id
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the root [LICENSE](../LICENSE) file for details.

## Support

For support and questions, open an issue on the [GitHub repository](https://github.com/cdtalley/Fall-Detection---Computer-Vision/issues).

---

