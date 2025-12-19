// LAFUFU Landing Page Interactive JavaScript

// Global variables
let audioContext;
let isPlaying = {};
let currentAudio = null;
let animationFrames = {};
let audioBuffers = {};
let audioElements = {};
let sequentialPlayback = false;

// EARS Audio Configuration for new nested structure
const earsAudioConfig = {
    datasets: ['EARS-Reverb', 'EARS-WHAM'],
    speakers: ['p102', 'p103', 'p104', 'p105'],
    methods: [
        {
            id: 'clean',
            name: 'Ground Truth',
            description: 'Original clean audio without distortion',
            badge: 'ground-truth',
            badgeText: 'Clean',
            color: '#10b981',
            priority: 1
        },
        {
            id: 'distorted',
            name: 'Distorted',
            description: 'Audio with reverberation or background noise',
            badge: 'original',
            badgeText: 'Distorted',
            color: '#ef4444',
            priority: 2
        },
        {
            id: 'LAFUFU128',
            name: 'LAFUFU<sub>128</sub>',
            description: 'Our method with 128-dimensional latent features',
            badge: 'ours',
            badgeText: 'Ours',
            color: '#6366f1',
            priority: 3
        },
        {
            id: 'LAFUFU192',
            name: 'LAFUFU<sub>192</sub>',
            description: 'Our method with 192-dimensional latent features',
            badge: 'ours',
            badgeText: 'Ours',
            color: '#6366f1',
            priority: 4
        },
        {
            id: 'LAFUFU256',
            name: 'LAFUFU<sub>256</sub>',
            description: 'Our method with 256-dimensional latent features',
            badge: 'ours',
            badgeText: 'Ours',
            color: '#6366f1',
            priority: 5
        },
        {
            id: 'SGMSE64',
            name: 'SGMSE+<sub>64</sub>',
            description: 'Score-based Generative Modeling with 64 dimensions',
            badge: 'sgmse',
            badgeText: 'SGMSE',
            color: '#f59e0b',
            priority: 6
        },
        {
            id: 'SGMSE96',
            name: 'SGMSE+<sub>96</sub>',
            description: 'Score-based Generative Modeling with 96 dimensions',
            badge: 'sgmse',
            badgeText: 'SGMSE',
            color: '#f59e0b',
            priority: 7
        },
        {
            id: 'SGMSE128',
            name: 'SGMSE+<sub>128</sub>',
            description: 'Score-based Generative Modeling with 128 dimensions',
            badge: 'sgmse',
            badgeText: 'SGMSE',
            color: '#f59e0b',
            priority: 8
        }
    ]
};

// Legacy WHAM Audio Configuration (kept for backward compatibility)
const whamAudioConfig = {
    methods: [
        {
            id: 'original',
            name: 'Original Noisy',
            description: 'Noisy audio with background noise at 0.4dB SNR',
            badge: 'original',
            badgeText: 'Noisy',
            filePattern: '_0.4dB.wav',
            color: '#ef4444'
        },
        {
            id: 'sgmse',
            name: 'SGMSE+',
            description: 'Speech restoration using Score-based Generative Modeling',
            badge: 'sgmse',
            badgeText: 'SGMSE+',
            filePattern: '_0.4dB-public.wav',
            color: '#f59e0b'
        },
        {
            id: 'sam',
            name: 'SAM Audio',
            description: 'Self-supervised Audio Masking approach',
            badge: 'sam',
            badgeText: 'SAM',
            filePattern: '_isolated_sound.wav',
            color: '#22d3ee'
        },
        {
            id: 'ours',
            name: 'LAFUFU-256',
            description: 'Our proposed method with frequency understanding',
            badge: 'ours',
            badgeText: 'Ours',
            filePattern: '_0.4dB-latent.wav',
            color: '#6366f1'
        },
        {
            id: 'ground-truth',
            name: 'Ground Truth',
            description: 'Clean audio without noise',
            badge: 'ground-truth',
            badgeText: 'Clean',
            filePattern: '.wav',
            color: '#10b981'
        }
    ]
};

// Initialize when DOM is loaded
document.addEventListener('DOMContentLoaded', function() {
    initializeApp();
});

function initializeApp() {
    initializeNavigation();
    initializeSpectrograms();
    initializeAudioControls();
    initializeCitationCopy();
    initializeScrollAnimations();
    initializeWHAMExamples();
    initializePlotImage();
    initializeEARSExamples();
    initializeCollapsibleSections();
}

// Navigation functionality
function initializeNavigation() {
    const navToggle = document.querySelector('.nav-toggle');
    const navMenu = document.querySelector('.nav-menu');
    const navLinks = document.querySelectorAll('.nav-link');

    // Only initialize navigation if elements exist
    if (navToggle && navMenu) {
        // Mobile menu toggle
        navToggle.addEventListener('click', function() {
            navMenu.classList.toggle('active');

            // Animate hamburger menu
            const spans = navToggle.querySelectorAll('span');
            spans.forEach((span, index) => {
                if (navMenu.classList.contains('active')) {
                    if (index === 0) span.style.transform = 'rotate(45deg) translate(5px, 5px)';
                    if (index === 1) span.style.opacity = '0';
                    if (index === 2) span.style.transform = 'rotate(-45deg) translate(7px, -6px)';
                } else {
                    span.style.transform = '';
                    span.style.opacity = '';
                }
            });
        });
    }

    // Smooth scrolling for navigation links
    if (navLinks.length > 0) {
        navLinks.forEach(link => {
            link.addEventListener('click', function(e) {
                e.preventDefault();
                const targetId = this.getAttribute('href').substring(1);
                const targetSection = document.getElementById(targetId);

                if (targetSection) {
                    const offsetTop = targetSection.offsetTop - 80; // Account for fixed navbar
                    window.scrollTo({
                        top: offsetTop,
                        behavior: 'smooth'
                    });

                    // Close mobile menu if open
                    if (navMenu) {
                        navMenu.classList.remove('active');
                    }
                }
            });
        });
    }

    // Navbar scroll effect
    const navbar = document.querySelector('.navbar');
    if (navbar) {
        window.addEventListener('scroll', function() {
            if (window.scrollY > 100) {
                navbar.style.background = 'rgba(255, 255, 255, 0.98)';
                navbar.style.boxShadow = '0 2px 20px rgba(0, 0, 0, 0.1)';
            } else {
                navbar.style.background = 'rgba(255, 255, 255, 0.95)';
                navbar.style.boxShadow = '';
            }
        });
    }
}

// Waveform visualization
function initializeWaveforms() {
    const waveformCanvases = document.querySelectorAll('.waveform-canvas');

    waveformCanvases.forEach(canvas => {
        drawWaveform(canvas);
    });
}

function drawWaveform(canvas, isAnimated = false) {
    const ctx = canvas.getContext('2d');
    const width = canvas.width;
    const height = canvas.height;

    // Clear canvas
    ctx.clearRect(0, 0, width, height);

    // Generate waveform data
    const amplitude = height * 0.3;
    const frequency = 0.02;
    const noise = 0.1;

    ctx.beginPath();
    ctx.strokeStyle = '#6366f1';
    ctx.lineWidth = 2;

    for (let x = 0; x < width; x++) {
        const y = height / 2 +
                 Math.sin(x * frequency) * amplitude +
                 Math.sin(x * frequency * 2.5) * amplitude * 0.3 +
                 (Math.random() - 0.5) * amplitude * noise;

        if (x === 0) {
            ctx.moveTo(x, y);
        } else {
            ctx.lineTo(x, y);
        }
    }

    ctx.stroke();

    // Add glow effect
    ctx.shadowColor = '#6366f1';
    ctx.shadowBlur = 10;
    ctx.stroke();
    ctx.shadowBlur = 0;
}

// Spectrogram visualization
function initializeSpectrograms() {
    const spectrogramCanvases = document.querySelectorAll('.spectrogram-canvas');

    spectrogramCanvases.forEach(canvas => {
        drawSpectrogram(canvas);
    });
}

function drawSpectrogram(canvas) {
    const ctx = canvas.getContext('2d');
    const width = canvas.width;
    const height = canvas.height;

    // Create spectrogram data
    const timeBins = 100;
    const freqBins = 50;
    const cellWidth = width / timeBins;
    const cellHeight = height / freqBins;

    for (let t = 0; t < timeBins; t++) {
        for (let f = 0; f < freqBins; f++) {
            // Generate intensity based on frequency and time
            const intensity = Math.sin(t * 0.1) * Math.cos(f * 0.2) +
                            Math.random() * 0.3 + 0.3;

            // Color based on intensity
            const hue = 200 + intensity * 60; // Blue to purple
            const lightness = 20 + intensity * 60;
            const alpha = 0.3 + intensity * 0.7;

            ctx.fillStyle = `hsla(${hue}, 70%, ${lightness}%, ${alpha})`;
            ctx.fillRect(t * cellWidth, f * cellHeight, cellWidth, cellHeight);
        }
    }

    // Remove frequency labels for cleaner spectrogram display
    // ctx.fillStyle = '#6b7280';
    // ctx.font = '10px Inter';
    // ctx.fillText('8kHz', 5, 15);
    // ctx.fillText('4kHz', 5, height / 2);
    // ctx.fillText('0Hz', 5, height - 5);
}

// Plot image initialization and optimization
function initializePlotImage() {
    const plotImage = document.querySelector('.hero-plot');

    if (plotImage) {
        // Add loading optimization
        plotImage.addEventListener('load', function() {
            // Add fade-in animation when image loads
            this.style.opacity = '0';
            this.style.transition = 'opacity 0.5s ease-in-out';

            setTimeout(() => {
                this.style.opacity = '1';
            }, 100);
        });

        // Add error handling
        plotImage.addEventListener('error', function() {
            console.error('Failed to load plot image');
            // Optionally show a fallback or placeholder
            this.style.display = 'none';

            // Show error message
            const plotContainer = document.querySelector('.plot-animation');
            if (plotContainer) {
                const errorMessage = document.createElement('div');
                errorMessage.className = 'plot-error';
                errorMessage.innerHTML = `
                    <div style="text-align: center; padding: 2rem; color: #6b7280;">
                        <div style="font-size: 3rem; margin-bottom: 1rem;">📊</div>
                        <p>Reverb ESTOI comparison plot</p>
                        <p style="font-size: 0.875rem; margin-top: 0.5rem;">Unable to load visualization</p>
                    </div>
                `;
                plotContainer.appendChild(errorMessage);
            }
        });

        // Add intersection observer for lazy loading effect
        if ('IntersectionObserver' in window) {
            const imageObserver = new IntersectionObserver((entries) => {
                entries.forEach(entry => {
                    if (entry.isIntersecting) {
                        const img = entry.target;
                        // Add a subtle animation when image comes into view
                        img.style.animation = 'fadeInUp 0.8s ease-out';
                        imageObserver.unobserve(img);
                    }
                });
            }, {
                threshold: 0.1,
                rootMargin: '50px'
            });

            imageObserver.observe(plotImage);
        }
    }
}

// Audio controls
function initializeAudioControls() {
    const playButtons = document.querySelectorAll('.play-btn');

    playButtons.forEach(button => {
        button.addEventListener('click', function() {
            const audioId = this.getAttribute('data-audio');
            toggleAudioPlayback(audioId, this);
        });
    });
}

function toggleAudioPlayback(audioId, button) {
    // Stop any currently playing audio
    if (currentAudio && currentAudio !== audioId) {
        stopAudio(currentAudio);
    }

    if (isPlaying[audioId]) {
        stopAudio(audioId);
        button.textContent = '▶️ Play';
        button.style.background = '#6366f1';
    } else {
        playAudio(audioId);
        button.textContent = '⏸️ Pause';
        button.style.background = '#ef4444';
    }
}

function playAudio(audioId) {
    isPlaying[audioId] = true;
    currentAudio = audioId;

    // Simulate audio playback with visual feedback
    const canvas = document.querySelector(`[id$="${audioId}"]`);
    if (canvas) {
        animateWaveformDuringPlayback(canvas, audioId);
    }

    // Simulate playback duration
    setTimeout(() => {
        if (isPlaying[audioId]) {
            stopAudio(audioId);
            const button = document.querySelector(`[data-audio="${audioId}"]`);
            if (button) {
                button.textContent = '▶️ Play';
                button.style.background = '#6366f1';
            }
        }
    }, getAudioDuration(audioId));
}

function stopAudio(audioId) {
    isPlaying[audioId] = false;
    if (currentAudio === audioId) {
        currentAudio = null;
    }

    // Stop animation
    if (animationFrames[audioId]) {
        cancelAnimationFrame(animationFrames[audioId]);
        delete animationFrames[audioId];
    }

    // Redraw static waveform
    const canvas = document.querySelector(`[id$="${audioId}"]`);
    if (canvas) {
        drawWaveform(canvas);
    }
}

function animateWaveformDuringPlayback(canvas, audioId) {
    const ctx = canvas.getContext('2d');
    const width = canvas.width;
    const height = canvas.height;
    let offset = 0;

    function animate() {
        if (!isPlaying[audioId]) return;

        ctx.clearRect(0, 0, width, height);

        // Create animated waveform
        const gradient = ctx.createLinearGradient(0, 0, width, 0);
        gradient.addColorStop(0, '#6366f1');
        gradient.addColorStop(0.5, '#22d3ee');
        gradient.addColorStop(1, '#6366f1');

        ctx.beginPath();
        ctx.strokeStyle = gradient;
        ctx.lineWidth = 2;

        for (let x = 0; x < width; x++) {
            const progress = x / width;
            const intensity = Math.sin(offset * 0.1 + progress * Math.PI * 2);
            const y = height / 2 +
                     Math.sin((x + offset) * 0.03) * height * 0.2 * intensity +
                     Math.cos((x + offset) * 0.02) * height * 0.1;

            if (x === 0) {
                ctx.moveTo(x, y);
            } else {
                ctx.lineTo(x, y);
            }
        }

        ctx.stroke();

        // Add playback progress indicator
        const progressX = (offset % width) / width * width;
        ctx.strokeStyle = '#ef4444';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(progressX, 0);
        ctx.lineTo(progressX, height);
        ctx.stroke();

        offset += 3;
        animationFrames[audioId] = requestAnimationFrame(animate);
    }

    animate();
}

function getAudioDuration(audioId) {
    // Simulate different durations for different audio files
    const durations = {
        'demo1-original': 3000,
        'demo1-restored': 3000,
        'demo2-original': 4000,
        'demo2-restored': 4000
    };
    return durations[audioId] || 3000;
}


// Citation copy functionality
function initializeCitationCopy() {
    const copyButton = document.getElementById('copy-citation');

    if (copyButton) {
        copyButton.addEventListener('click', function() {
            const citationText = document.querySelector('.citation-box pre code').textContent;

            navigator.clipboard.writeText(citationText).then(() => {
                const originalText = this.textContent;
                this.textContent = '✅ Copied!';
                this.style.background = '#10b981';

                setTimeout(() => {
                    this.textContent = originalText;
                    this.style.background = '';
                }, 2000);
            }).catch(err => {
                console.error('Failed to copy citation:', err);

                // Fallback for older browsers
                const textArea = document.createElement('textarea');
                textArea.value = citationText;
                document.body.appendChild(textArea);
                textArea.select();
                document.execCommand('copy');
                document.body.removeChild(textArea);

                const originalText = this.textContent;
                this.textContent = '✅ Copied!';
                this.style.background = '#10b981';

                setTimeout(() => {
                    this.textContent = originalText;
                    this.style.background = '';
                }, 2000);
            });
        });
    }
}

// Scroll animations
function initializeScrollAnimations() {
    const observerOptions = {
        threshold: 0.1,
        rootMargin: '0px 0px -50px 0px'
    };

    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.classList.add('fade-in-up');
                observer.unobserve(entry.target);
            }
        });
    }, observerOptions);

    // Observe elements for animation
    const animatedElements = document.querySelectorAll(
        '.section-title, .abstract-text, .author-card, .demo-example, .metric-card, .resource-card'
    );

    animatedElements.forEach(element => {
        observer.observe(element);
    });
}

// Utility functions
function debounce(func, wait) {
    let timeout;
    return function executedFunction(...args) {
        const later = () => {
            clearTimeout(timeout);
            func(...args);
        };
        clearTimeout(timeout);
        timeout = setTimeout(later, wait);
    };
}

// Handle window resize
window.addEventListener('resize', debounce(() => {
    // Redraw canvases on resize
    const waveformCanvases = document.querySelectorAll('.waveform-canvas');
    waveformCanvases.forEach(canvas => {
        drawWaveform(canvas);
    });

    const spectrogramCanvases = document.querySelectorAll('.spectrogram-canvas');
    spectrogramCanvases.forEach(canvas => {
        drawSpectrogram(canvas);
    });
}, 250));

// Keyboard navigation
document.addEventListener('keydown', function(e) {
    // Escape key to stop audio
    if (e.key === 'Escape' && currentAudio) {
        stopAudio(currentAudio);
        const button = document.querySelector(`[data-audio="${currentAudio}"]`);
        if (button) {
            button.textContent = '▶️ Play';
            button.style.background = '#6366f1';
        }
    }

    // Space bar to play/pause (when not focused on inputs)
    if (e.key === ' ' && document.activeElement.tagName !== 'INPUT') {
        e.preventDefault();
        // Find first play button and toggle it
        const firstPlayButton = document.querySelector('.play-btn');
        if (firstPlayButton) {
            firstPlayButton.click();
        }
    }
});

// Performance monitoring
if (window.performance && window.performance.mark) {
    window.performance.mark('app-start');

    window.addEventListener('load', () => {
        window.performance.mark('app-loaded');
        window.performance.measure('app-load-time', 'app-start', 'app-loaded');

        const measure = window.performance.getEntriesByName('app-load-time')[0];
        console.log(`App loaded in ${measure.duration.toFixed(2)}ms`);
    });
}

// Error handling
window.addEventListener('error', function(e) {
    console.error('JavaScript error:', e.error);

    // Show user-friendly error message
    const errorDiv = document.createElement('div');
    errorDiv.style.cssText = `
        position: fixed;
        top: 20px;
        right: 20px;
        background: #ef4444;
        color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        z-index: 10000;
        max-width: 300px;
    `;
    errorDiv.textContent = 'An error occurred. Some features may not work correctly.';
    document.body.appendChild(errorDiv);

    setTimeout(() => {
        if (errorDiv.parentNode) {
            errorDiv.parentNode.removeChild(errorDiv);
        }
    }, 5000);
});

// WHAM Examples Initialization
function initializeWHAMExamples() {
    const whamExamples = document.querySelectorAll('.wham-example');

    whamExamples.forEach(example => {
        const folder = example.getAttribute('data-example-folder');
        const gridId = example.querySelector('.wham-audio-grid').id;
        createWHAMAudioGrid(gridId, folder);
    });

    // Initialize comparison controls
    initializeComparisonControls();
}

// Create WHAM Audio Grid
function createWHAMAudioGrid(gridId, folder) {
    const grid = document.getElementById(gridId);
    if (!grid) return;

    // Clear existing content
    grid.innerHTML = '';

    // Create audio tracks for each method
    whamAudioConfig.methods.forEach(method => {
        const track = createWHAMAudioTrack(method, folder, gridId);
        grid.appendChild(track);
    });

    // Load audio files and create visualizations
    loadWHAMAudioFiles(folder, gridId);
}

// Create individual audio track with new 2-column layout
function createWHAMAudioTrack(method, folder, gridId) {
    const track = document.createElement('div');
    track.className = `wham-audio-track ${method.id}`;
    track.setAttribute('data-method', method.id);
    track.setAttribute('data-folder', folder);

    // Add special classes for our method and ground truth
    if (method.id === 'ours') {
        track.classList.add('ours');
    } else if (method.id === 'ground-truth') {
        track.classList.add('ground-truth');
    }

    track.innerHTML = `
        <div class="info-waveform-column">
            <div class="method-label-row">
                <div class="method-name">
                    ${method.name}
                    ${method.id === 'ours' ? `<span class="method-badge ${method.badge}">${method.badgeText}</span>` : ''}
                </div>
            </div>
            <div class="method-controls-row">
                <div class="wham-audio-controls">
                    <button class="wham-play-btn" id="play-${gridId}-${method.id}" data-audio="${gridId}-${method.id}">
                        <span class="play-icon">▶️</span>
                    </button>
                    <div class="wham-audio-info">
                        <div class="wham-audio-duration" id="duration-${gridId}-${method.id}">Loading...</div>
                    </div>
                </div>
            </div>
            <div class="waveform-section">
                <div class="wham-waveform-container">
                    <canvas class="wham-waveform-canvas" id="waveform-${gridId}-${method.id}" width="400" height="55"></canvas>
                    <div class="audio-progress" id="progress-${gridId}-${method.id}" style="width: 0%;"></div>
                </div>
            </div>
        </div>

        <div class="spectrogram-column">
            <div class="wham-spectrogram-container">
                <canvas class="wham-spectrogram-canvas" id="spectrogram-${gridId}-${method.id}" width="1800" height="173"></canvas>
            </div>
        </div>
    `;

    return track;
}

// Load WHAM audio files
async function loadWHAMAudioFiles(folder, gridId) {
    try {
        // Initialize audio context if not already done
        if (!audioContext) {
            audioContext = new (window.AudioContext || window.webkitAudioContext)();
        }

        // Load audio files for each method
        for (const method of whamAudioConfig.methods) {
            const audioId = `${gridId}-${method.id}`;
            const fileName = getAudioFileName(folder, method);
            const filePath = `data/examples/${folder}/${fileName}`;

            try {
                // Show loading state
                const track = document.querySelector(`[data-method="${method.id}"][data-folder="${folder}"]`);
                if (track) {
                    track.classList.add('loading');
                }

                // Load and decode audio file
                const response = await fetch(filePath);
                if (!response.ok) {
                    throw new Error(`Failed to load ${filePath}: ${response.status}`);
                }

                const arrayBuffer = await response.arrayBuffer();
                const audioBuffer = await audioContext.decodeAudioData(arrayBuffer);

                // Store audio buffer
                audioBuffers[audioId] = audioBuffer;

                // Create audio element for playback
                const audioElement = new Audio(filePath);
                audioElements[audioId] = audioElement;

                // Update duration display
                const duration = audioBuffer.duration;
                const durationElement = document.getElementById(`duration-${audioId}`);
                if (durationElement) {
                    durationElement.textContent = formatDuration(duration);
                }

                // Generate visualizations
                await generateWaveform(audioId, audioBuffer);
                await generateSpectrogram(audioId, audioBuffer);

                // Remove loading state
                if (track) {
                    track.classList.remove('loading');
                }

                // Add play button event listener
                const playButton = document.getElementById(`play-${audioId}`);
                if (playButton) {
                    playButton.addEventListener('click', () => toggleWHAMAudio(audioId));
                }

            } catch (error) {
                console.error(`Error loading audio for ${method.id}:`, error);

                // Show error state
                const durationElement = document.getElementById(`duration-${audioId}`);
                if (durationElement) {
                    durationElement.textContent = 'Error';
                    durationElement.style.color = '#ef4444';
                }

                // Remove loading state
                const track = document.querySelector(`[data-method="${method.id}"][data-folder="${folder}"]`);
                if (track) {
                    track.classList.remove('loading');
                }
            }
        }

    } catch (error) {
        console.error('Error loading WHAM audio files:', error);
    }
}

// Get audio file name based on method and folder
function getAudioFileName(folder, method) {
    // For WHAM examples, we need to find the base filename
    const baseNames = {
        'WHAM/01': '00007',
        'WHAM/02': '00007'
    };

    const baseName = baseNames[folder] || '00007';
    return baseName + method.filePattern;
}

// Create reusable WHAM example for any folder
function createWHAMExample(folder, title, description) {
    const demoContainer = document.querySelector('.demo-container');
    if (!demoContainer) return;

    const exampleId = folder.replace(/\//g, '-').toLowerCase();
    const existingExample = document.getElementById(`wham-${exampleId}`);

    // Remove existing example if it exists
    if (existingExample) {
        existingExample.remove();
    }

    const exampleDiv = document.createElement('div');
    exampleDiv.className = 'demo-example wham-example';
    exampleDiv.setAttribute('data-example-folder', folder);
    exampleDiv.id = `wham-${exampleId}`;

    exampleDiv.innerHTML = `
        <h3>${title}</h3>
        <p class="example-description">${description}</p>

        <div class="wham-audio-grid" id="wham-${exampleId}-grid">
            <!-- Audio tracks will be dynamically generated here -->
        </div>

        <!-- Compact Audio Controls -->
        <div class="compact-audio-controls">
            <button class="btn-compact" id="play-all-${exampleId}-btn">▶️ Play All</button>
            <button class="btn-compact" id="download-${exampleId}-btn">📥 Download All</button>
        </div>
    `;

    // Add to demo container
    demoContainer.appendChild(exampleDiv);

    // Initialize the new example
    const gridId = `wham-${exampleId}-grid`;
    createWHAMAudioGrid(gridId, folder);

    // Initialize controls for this specific example
    initializeExampleControls(exampleId, gridId);
}

// Initialize controls for a specific example
function initializeExampleControls(exampleId, gridId) {
    // Play All button
    const playAllBtn = document.getElementById(`play-all-${exampleId}-btn`);
    if (playAllBtn) {
        playAllBtn.addEventListener('click', () => toggleSequentialPlaybackForExample(exampleId, gridId));
    }

    // Download All button
    const downloadAllBtn = document.getElementById(`download-${exampleId}-btn`);
    if (downloadAllBtn) {
        downloadAllBtn.addEventListener('click', () => downloadAllAudioForExample(exampleId));
    }
}

// Toggle sequential playback for specific example
async function toggleSequentialPlaybackForExample(exampleId, gridId) {
    const button = document.getElementById(`play-all-${exampleId}-btn`);

    if (sequentialPlayback) {
        // Stop sequential playback
        sequentialPlayback = false;
        button.innerHTML = '▶️ Play All (Sequential)';
        button.classList.remove('playing');

        // Stop all audio
        Object.keys(isPlaying).forEach(id => {
            if (isPlaying[id]) {
                toggleWHAMAudio(id);
            }
        });
    } else {
        // Start sequential playback
        sequentialPlayback = true;
        button.innerHTML = '⏸️ Stop Sequential';
        button.classList.add('playing');

        await playSequentiallyForExample(exampleId, gridId);
    }
}

// Play audio methods sequentially for specific example
async function playSequentiallyForExample(exampleId, gridId) {
    if (!sequentialPlayback) return;

    const methods = whamAudioConfig.methods;

    for (const method of methods) {
        if (!sequentialPlayback) break;

        const audioId = `${gridId}-${method.id}`;
        const audioElement = audioElements[audioId];

        if (audioElement && !isPlaying[audioId]) {
            toggleWHAMAudio(audioId);

            // Wait for audio to finish
            await new Promise(resolve => {
                audioElement.onended = resolve;

                // Also resolve if sequential playback is stopped
                const checkInterval = setInterval(() => {
                    if (!sequentialPlayback || !isPlaying[audioId]) {
                        clearInterval(checkInterval);
                        resolve();
                    }
                }, 100);
            });
        }
    }

    // Reset sequential playback
    sequentialPlayback = false;
    const button = document.getElementById(`play-all-${exampleId}-btn`);
    if (button) {
        button.innerHTML = '▶️ Play All (Sequential)';
        button.classList.remove('playing');
    }
}


// Download all audio files for specific example
function downloadAllAudioForExample(exampleId) {
    const button = document.getElementById(`download-${exampleId}-btn`);
    const originalText = button.innerHTML;

    button.innerHTML = '⏳ Preparing...';
    button.disabled = true;

    // Extract folder from example ID
    const folder = exampleId.replace('wham-', '').replace(/-/g, '/');

    const downloadPromises = whamAudioConfig.methods.map(async method => {
        const fileName = getAudioFileName(folder, method);
        const filePath = `data/examples/${folder}/${fileName}`;

        try {
            const response = await fetch(filePath);
            const blob = await response.blob();
            const url = URL.createObjectURL(blob);

            const a = document.createElement('a');
            a.href = url;
            a.download = fileName;
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);

            URL.revokeObjectURL(url);
        } catch (error) {
            console.error(`Failed to download ${fileName}:`, error);
        }
    });

    Promise.all(downloadPromises).then(() => {
        button.innerHTML = '✅ Downloaded!';
        setTimeout(() => {
            button.innerHTML = originalText;
            button.disabled = false;
        }, 2000);
    }).catch(error => {
        console.error('Download failed:', error);
        button.innerHTML = '❌ Download Failed';
        setTimeout(() => {
            button.innerHTML = originalText;
            button.disabled = false;
        }, 2000);
    });
}

// Utility function to add new examples dynamically
function addWHAMExample(folder, title, description) {
    createWHAMExample(folder, title, description);
}

// Generate waveform from audio buffer
async function generateWaveform(audioId, audioBuffer) {
    const canvas = document.getElementById(`waveform-${audioId}`);
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    const width = canvas.width;
    const height = canvas.height;

    // Get audio data
    const channelData = audioBuffer.getChannelData(0);
    const step = Math.ceil(channelData.length / width);
    const amp = height / 2;

    // Clear canvas
    ctx.clearRect(0, 0, width, height);

    // Draw waveform
    ctx.beginPath();
    ctx.moveTo(0, amp);
    ctx.strokeStyle = '#6366f1';
    ctx.lineWidth = 1;

    for (let i = 0; i < width; i++) {
        let min = 1.0;
        let max = -1.0;

        for (let j = 0; j < step; j++) {
            const datum = channelData[(i * step) + j];
            if (datum < min) min = datum;
            if (datum > max) max = datum;
        }

        ctx.lineTo(i, (1 + min) * amp);
        ctx.lineTo(i, (1 + max) * amp);
    }

    ctx.stroke();

    // Add gradient fill
    const gradient = ctx.createLinearGradient(0, 0, 0, height);
    gradient.addColorStop(0, 'rgba(99, 102, 241, 0.3)');
    gradient.addColorStop(0.5, 'rgba(99, 102, 241, 0.1)');
    gradient.addColorStop(1, 'rgba(99, 102, 241, 0.3)');

    ctx.fillStyle = gradient;
    ctx.fill();
}

// Generate spectrogram from audio buffer using Web Audio API
async function generateSpectrogram(audioId, audioBuffer) {
    const canvas = document.getElementById(`spectrogram-${audioId}`);
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    const width = canvas.width;
    const height = canvas.height;

    // Clear canvas
    ctx.clearRect(0, 0, width, height);

    // Create offline audio context for processing
    const offlineContext = new OfflineAudioContext(
        1, // mono
        audioBuffer.length,
        audioBuffer.sampleRate
    );

    // Create source and analyser
    const source = offlineContext.createBufferSource();
    const analyser = offlineContext.createAnalyser();

    // Configure analyser for high-resolution spectrogram
    analyser.fftSize = 4096; // Increased for better frequency resolution
    analyser.smoothingTimeConstant = 0.85; // Slightly smoother
    analyser.minDecibels = -100; // Wider dynamic range
    analyser.maxDecibels = -20; // Better headroom

    // Connect nodes
    source.buffer = audioBuffer;
    source.connect(analyser);
    analyser.connect(offlineContext.destination);

    // Start processing
    source.start(0);

    // Render the audio
    const renderedBuffer = await offlineContext.startRendering();

    // Create high-resolution spectrogram data
    const spectrogramData = await computeRealSpectrogram(analyser, audioBuffer, width, height);

    // Draw enhanced spectrogram
    drawEnhancedSpectrogram(ctx, spectrogramData, width, height);

    // Remove frequency labels for cleaner spectrogram display
    // addEnhancedFrequencyLabels(ctx, width, height, audioBuffer.sampleRate);
}

// Compute real spectrogram data using Web Audio API (enhanced high-resolution version)
async function computeRealSpectrogram(analyser, audioBuffer, width, height) {
    const fftSize = analyser.fftSize;
    const frequencyBinCount = analyser.frequencyBinCount;
    const sampleRate = audioBuffer.sampleRate;
    const duration = audioBuffer.duration;

    // Calculate enhanced time and frequency parameters for higher resolution
    const timeSteps = Math.min(width, Math.floor(duration * 16)); // 16 time steps per second for better detail
    const freqBins = Math.min(height, frequencyBinCount / 3); // Use more frequency bins for better detail
    const hopSize = Math.floor(audioBuffer.length / timeSteps);

    const spectrogram = [];

    // Process audio buffer in chunks with higher resolution
    for (let t = 0; t < timeSteps; t++) {
        const startSample = t * hopSize;
        const endSample = Math.min(startSample + fftSize, audioBuffer.length);

        if (startSample >= audioBuffer.length) break;

        // Extract chunk of audio data
        const chunk = audioBuffer.getChannelData(0).slice(startSample, endSample);

        // Apply windowing function (Hanning window) to reduce spectral leakage
        const windowedChunk = applyWindow(chunk, 'hanning');

        // Compute FFT using Web Audio API
        const fftResult = await computeFFT(windowedChunk, fftSize);

        // Process frequency bins with enhanced logarithmic scaling
        const frame = [];
        for (let f = 0; f < freqBins; f++) {
            // Enhanced logarithmic frequency scaling for better low-frequency visibility
            const logScale = Math.pow(f / freqBins, 1.5); // Less aggressive than square
            const logIndex = Math.floor(logScale * (fftResult.length / 2));
            const magnitude = fftResult[logIndex] || 0;
            const intensity = magnitude / fftSize; // Normalize

            // Enhanced dynamic range compression with better perceptual mapping
            const compressedIntensity = Math.log10(1 + intensity * 200) / Math.log10(201);
            frame.push(Math.min(1.0, compressedIntensity));
        }

        spectrogram.push(frame);
    }

    return spectrogram;
}

// Apply windowing function to reduce spectral leakage
function applyWindow(data, windowType = 'hanning') {
    const windowed = new Float32Array(data.length);

    for (let i = 0; i < data.length; i++) {
        let windowValue;

        switch (windowType) {
            case 'hanning':
                windowValue = 0.5 * (1 - Math.cos(2 * Math.PI * i / (data.length - 1)));
                break;
            case 'hamming':
                windowValue = 0.54 - 0.46 * Math.cos(2 * Math.PI * i / (data.length - 1));
                break;
            default:
                windowValue = 1.0;
        }

        windowed[i] = data[i] * windowValue;
    }

    return windowed;
}

// Compute FFT using Web Audio API (offline processing)
async function computeFFT(data, fftSize) {
    // Create offline audio context for FFT computation
    const offlineContext = new OfflineAudioContext(1, fftSize, 44100);

    // Create buffer from data
    const buffer = offlineContext.createBuffer(1, fftSize, 44100);
    const channelData = buffer.getChannelData(0);

    // Copy data to buffer (pad with zeros if necessary)
    for (let i = 0; i < Math.min(data.length, fftSize); i++) {
        channelData[i] = data[i];
    }

    // Create analyser for FFT
    const analyser = offlineContext.createAnalyser();
    analyser.fftSize = fftSize;

    // Create source and connect
    const source = offlineContext.createBufferSource();
    source.buffer = buffer;
    source.connect(analyser);
    analyser.connect(offlineContext.destination);

    // Start and render
    source.start(0);
    await offlineContext.startRendering();

    // Get frequency data
    const frequencyData = new Uint8Array(analyser.frequencyBinCount);
    analyser.getByteFrequencyData(frequencyData);

    // Convert to magnitudes
    const magnitudes = new Float32Array(analyser.frequencyBinCount);
    for (let i = 0; i < frequencyData.length; i++) {
        magnitudes[i] = frequencyData[i];
    }

    return magnitudes;
}

// Draw spectrogram from computed data
function drawSpectrogramFromData(ctx, spectrogramData, width, height) {
    const timeSteps = spectrogramData.length;
    const freqBins = spectrogramData[0].length;
    const cellWidth = width / timeSteps;
    const cellHeight = height / freqBins;

    // Create image data for better performance
    const imageData = ctx.createImageData(width, height);
    const data = imageData.data;

    for (let t = 0; t < timeSteps; t++) {
        for (let f = 0; f < freqBins; f++) {
            const intensity = spectrogramData[t][f];

            // Calculate pixel coordinates
            const x = Math.floor(t * cellWidth);
            const y = height - Math.floor((f + 1) * cellHeight); // Flip vertically

            // Convert intensity to color (blue -> green -> yellow -> red)
            let r, g, b;
            if (intensity < 0.25) {
                // Blue to cyan
                r = 0;
                g = Math.floor(intensity * 4 * 255);
                b = 255;
            } else if (intensity < 0.5) {
                // Cyan to green
                r = 0;
                g = 255;
                b = Math.floor((1 - (intensity - 0.25) * 4) * 255);
            } else if (intensity < 0.75) {
                // Green to yellow
                r = Math.floor((intensity - 0.5) * 4 * 255);
                g = 255;
                b = 0;
            } else {
                // Yellow to red
                r = 255;
                g = Math.floor((1 - (intensity - 0.75) * 4) * 255);
                b = 0;
            }

            // Fill the cell
            for (let px = 0; px < Math.ceil(cellWidth); px++) {
                for (let py = 0; py < Math.ceil(cellHeight); py++) {
                    const pixelX = x + px;
                    const pixelY = y + py;

                    if (pixelX < width && pixelY < height && pixelX >= 0 && pixelY >= 0) {
                        const index = (pixelY * width + pixelX) * 4;
                        data[index] = r;
                        data[index + 1] = g;
                        data[index + 2] = b;
                        data[index + 3] = Math.floor(intensity * 255); // Alpha based on intensity
                    }
                }
            }
        }
    }

    ctx.putImageData(imageData, 0, 0);
}

// Enhanced spectrogram drawing with perceptually uniform color mapping
function drawEnhancedSpectrogram(ctx, spectrogramData, width, height) {
    const timeSteps = spectrogramData.length;
    const freqBins = spectrogramData[0].length;
    const cellWidth = width / timeSteps;
    const cellHeight = height / freqBins;

    // Create high-resolution image data for better performance
    const imageData = ctx.createImageData(width, height);
    const data = imageData.data;

    for (let t = 0; t < timeSteps; t++) {
        for (let f = 0; f < freqBins; f++) {
            const intensity = spectrogramData[t][f];

            // Calculate pixel coordinates with sub-pixel precision
            const x = Math.floor(t * cellWidth);
            const y = height - Math.floor((f + 1) * cellHeight); // Flip vertically

            // Use perceptually uniform color mapping (Viridis-inspired)
            const color = getPerceptuallyUniformColor(intensity);

            // Fill the cell with anti-aliasing
            for (let px = 0; px < Math.ceil(cellWidth); px++) {
                for (let py = 0; py < Math.ceil(cellHeight); py++) {
                    const pixelX = x + px;
                    const pixelY = y + py;

                    if (pixelX < width && pixelY < height && pixelX >= 0 && pixelY >= 0) {
                        const index = (pixelY * width + pixelX) * 4;
                        data[index] = color.r;
                        data[index + 1] = color.g;
                        data[index + 2] = color.b;
                        data[index + 3] = Math.floor(intensity * 255); // Alpha based on intensity
                    }
                }
            }
        }
    }

    ctx.putImageData(imageData, 0, 0);
}

// Enhanced vibrant color mapping function for much more intense spectrogram colors
function getPerceptuallyUniformColor(intensity) {
    // Clamp intensity to [0, 1] range and boost it for more vibrancy
    intensity = Math.max(0, Math.min(1, intensity));

    // Apply intensity boost to make colors much more vibrant
    const boostedIntensity = Math.pow(intensity, 0.6); // Less aggressive curve for brighter colors

    let r, g, b;

    if (boostedIntensity < 0.2) {
        // Deep blue to bright blue
        const t = boostedIntensity / 0.2;
        r = Math.floor(0 * (1 - t) + 0 * t);
        g = Math.floor(50 * (1 - t) + 100 * t);
        b = Math.floor(100 * (1 - t) + 255 * t);
    } else if (boostedIntensity < 0.4) {
        // Bright blue to cyan
        const t = (boostedIntensity - 0.2) / 0.2;
        r = Math.floor(0 * (1 - t) + 0 * t);
        g = Math.floor(100 * (1 - t) + 200 * t);
        b = Math.floor(255 * (1 - t) + 255 * t);
    } else if (boostedIntensity < 0.6) {
        // Cyan to bright green
        const t = (boostedIntensity - 0.4) / 0.2;
        r = Math.floor(0 * (1 - t) + 50 * t);
        g = Math.floor(200 * (1 - t) + 255 * t);
        b = Math.floor(255 * (1 - t) + 100 * t);
    } else if (boostedIntensity < 0.8) {
        // Bright green to yellow
        const t = (boostedIntensity - 0.6) / 0.2;
        r = Math.floor(50 * (1 - t) + 255 * t);
        g = Math.floor(255 * (1 - t) + 255 * t);
        b = Math.floor(100 * (1 - t) + 50 * t);
    } else {
        // Yellow to bright orange/red
        const t = (boostedIntensity - 0.8) / 0.2;
        r = Math.floor(255 * (1 - t) + 255 * t);
        g = Math.floor(255 * (1 - t) + 150 * t);
        b = Math.floor(50 * (1 - t) + 0 * t);
    }

    return { r, g, b };
}

// Enhanced frequency labels with white text and no background
function addEnhancedFrequencyLabels(ctx, width, height, sampleRate) {
    const nyquistFreq = sampleRate / 2;

    // Set up text styling with white color for visibility on dark backgrounds
    ctx.fillStyle = '#ffffff';
    ctx.font = '11px Inter, sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';

    // Add text shadow for better visibility on both light and dark backgrounds
    ctx.shadowColor = 'rgba(0, 0, 0, 0.8)';
    ctx.shadowBlur = 2;
    ctx.shadowOffsetX = 1;
    ctx.shadowOffsetY = 1;

    // Define frequency points for labels
    const frequencies = [
        { freq: 0, label: '0Hz' },
        { freq: nyquistFreq * 0.0625, label: `${Math.round(nyquistFreq * 0.0625 / 1000)}kHz` },
        { freq: nyquistFreq * 0.125, label: `${Math.round(nyquistFreq * 0.125 / 1000)}kHz` },
        { freq: nyquistFreq * 0.25, label: `${Math.round(nyquistFreq * 0.25 / 1000)}kHz` },
        { freq: nyquistFreq * 0.5, label: `${Math.round(nyquistFreq * 0.5 / 1000)}kHz` },
        { freq: nyquistFreq * 0.75, label: `${Math.round(nyquistFreq * 0.75 / 1000)}kHz` },
        { freq: nyquistFreq, label: `${Math.round(nyquistFreq / 1000)}kHz` }
    ];

    // Draw subtle grid lines and labels
    frequencies.forEach(({ freq, label }) => {
        // Calculate y position (inverted because spectrogram is drawn from top to bottom)
        const y = height - Math.floor((freq / nyquistFreq) * height);

        // Draw subtle grid line
        if (freq > 0 && freq < nyquistFreq) {
            ctx.strokeStyle = 'rgba(156, 163, 175, 0.2)';
            ctx.lineWidth = 0.5;
            ctx.beginPath();
            ctx.moveTo(0, y);
            ctx.lineTo(width, y);
            ctx.stroke();
        }

        // Draw frequency label with white text and no background
        ctx.fillText(label, 8, y);
    });

    // Reset shadow for time axis indicator
    ctx.shadowColor = 'transparent';
    ctx.shadowBlur = 0;
    ctx.shadowOffsetX = 0;
    ctx.shadowOffsetY = 0;

    // Add time axis indicator at the bottom with white text
    ctx.fillStyle = 'rgba(255, 255, 255, 0.8)';
    ctx.font = '10px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Time →', width / 2, height - 5);
}

// Add frequency labels to spectrogram (legacy function for backward compatibility)
function addFrequencyLabels(ctx, width, height, sampleRate) {
    // Delegate to enhanced version
    addEnhancedFrequencyLabels(ctx, width, height, sampleRate);
}

// Toggle WHAM audio playback
function toggleWHAMAudio(audioId) {
    const audioElement = audioElements[audioId];
    const playButton = document.getElementById(`play-${audioId}`);
    const playIcon = playButton.querySelector('.play-icon');
    const track = document.querySelector(`[data-method="${audioId.split('-').pop()}"]`);

    if (!audioElement) {
        console.error(`Audio element not found for ${audioId}`);
        return;
    }

    if (isPlaying[audioId]) {
        // Pause audio
        audioElement.pause();
        isPlaying[audioId] = false;

        playIcon.textContent = '▶️';
        playButton.classList.remove('playing');
        track.classList.remove('playing');

        // Stop progress animation
        stopProgressAnimation(audioId);

    } else {
        // Stop any other playing audio
        Object.keys(isPlaying).forEach(id => {
            if (isPlaying[id]) {
                toggleWHAMAudio(id);
            }
        });

        // Play audio
        audioElement.currentTime = 0;
        audioElement.play();
        isPlaying[audioId] = true;
        currentAudio = audioId;

        playIcon.textContent = '⏸️';
        playButton.classList.add('playing');
        track.classList.add('playing');

        // Start progress animation
        startProgressAnimation(audioId);

        // Handle audio end
        audioElement.onended = () => {
            isPlaying[audioId] = false;
            playIcon.textContent = '▶️';
            playButton.classList.remove('playing');
            track.classList.remove('playing');
            stopProgressAnimation(audioId);
        };
    }
}

// Start progress animation
function startProgressAnimation(audioId) {
    const audioElement = audioElements[audioId];
    const progressBar = document.getElementById(`progress-${audioId}`);

    if (!audioElement || !progressBar) return;

    function updateProgress() {
        if (!isPlaying[audioId]) return;

        const progress = (audioElement.currentTime / audioElement.duration) * 100;
        progressBar.style.width = `${progress}%`;

        requestAnimationFrame(updateProgress);
    }

    updateProgress();
}

// Stop progress animation
function stopProgressAnimation(audioId) {
    const progressBar = document.getElementById(`progress-${audioId}`);
    if (progressBar) {
        progressBar.style.width = '0%';
    }
}


// Initialize comparison controls
function initializeComparisonControls() {
    // Play All button
    const playAllBtn = document.getElementById('play-all-btn');
    if (playAllBtn) {
        playAllBtn.addEventListener('click', toggleSequentialPlayback);
    }

    // Download All button
    const downloadAllBtn = document.getElementById('download-all-btn');
    if (downloadAllBtn) {
        downloadAllBtn.addEventListener('click', downloadAllAudio);
    }
}

// Toggle sequential playback
function toggleSequentialPlayback() {
    const button = document.getElementById('play-all-btn');

    if (sequentialPlayback) {
        // Stop sequential playback
        sequentialPlayback = false;
        button.innerHTML = '▶️ Play All (Sequential)';
        button.classList.remove('playing');

        // Stop all audio
        Object.keys(isPlaying).forEach(id => {
            if (isPlaying[id]) {
                toggleWHAMAudio(id);
            }
        });
    } else {
        // Start sequential playback
        sequentialPlayback = true;
        button.innerHTML = '⏸️ Stop Sequential';
        button.classList.add('playing');

        playSequentially();
    }
}

// Play audio methods sequentially
async function playSequentially() {
    if (!sequentialPlayback) return;

    const methods = whamAudioConfig.methods;
    const gridId = 'wham-example-1'; // Assuming single grid for now

    for (const method of methods) {
        if (!sequentialPlayback) break;

        const audioId = `${gridId}-${method.id}`;
        const audioElement = audioElements[audioId];

        if (audioElement && !isPlaying[audioId]) {
            toggleWHAMAudio(audioId);

            // Wait for audio to finish
            await new Promise(resolve => {
                audioElement.onended = resolve;

                // Also resolve if sequential playback is stopped
                const checkInterval = setInterval(() => {
                    if (!sequentialPlayback || !isPlaying[audioId]) {
                        clearInterval(checkInterval);
                        resolve();
                    }
                }, 100);
            });
        }
    }

    // Reset sequential playback
    sequentialPlayback = false;
    const button = document.getElementById('play-all-btn');
    button.innerHTML = '▶️ Play All (Sequential)';
    button.classList.remove('playing');
}


// Download all audio files
function downloadAllAudio() {
    const button = document.getElementById('download-all-btn');
    const originalText = button.innerHTML;

    button.innerHTML = '⏳ Preparing...';
    button.disabled = true;

    // Get all audio file paths
    const folder = 'WHAM/01';
    const downloadPromises = whamAudioConfig.methods.map(async method => {
        const fileName = getAudioFileName(folder, method);
        const filePath = `data/examples/${folder}/${fileName}`;

        try {
            const response = await fetch(filePath);
            const blob = await response.blob();
            const url = URL.createObjectURL(blob);

            const a = document.createElement('a');
            a.href = url;
            a.download = fileName;
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);

            URL.revokeObjectURL(url);
        } catch (error) {
            console.error(`Failed to download ${fileName}:`, error);
        }
    });

    Promise.all(downloadPromises).then(() => {
        button.innerHTML = '✅ Downloaded!';
        setTimeout(() => {
            button.innerHTML = originalText;
            button.disabled = false;
        }, 2000);
    }).catch(error => {
        console.error('Download failed:', error);
        button.innerHTML = '❌ Download Failed';
        setTimeout(() => {
            button.innerHTML = originalText;
            button.disabled = false;
        }, 2000);
    });
}

// Format duration in MM:SS format
function formatDuration(seconds) {
    const minutes = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${minutes}:${secs.toString().padStart(2, '0')}`;
}

// EARS Examples Initialization
function initializeEARSExamples() {
    // Generate speaker sections for each dataset
    earsAudioConfig.datasets.forEach(dataset => {
        generateSpeakerSections(dataset);
    });
}

// Generate speaker sections for a dataset
function generateSpeakerSections(dataset) {
    const contentId = dataset.toLowerCase().replace('-', '-') + '-content';
    const contentContainer = document.getElementById(contentId);

    if (!contentContainer) {
        console.error(`Content container not found: ${contentId}`);
        return;
    }

    // Clear existing content
    contentContainer.innerHTML = '';

    // Create speaker sections
    earsAudioConfig.speakers.forEach(speaker => {
        const speakerSection = createSpeakerSection(dataset, speaker);
        contentContainer.appendChild(speakerSection);
    });
}

// Create individual speaker section
function createSpeakerSection(dataset, speaker) {
    const section = document.createElement('div');
    section.className = 'speaker-section';
    section.setAttribute('data-dataset', dataset);
    section.setAttribute('data-speaker', speaker);

    const speakerId = `${dataset.toLowerCase().replace('-', '-')}-${speaker}`;

    section.innerHTML = `
        <div class="speaker-header" data-speaker-id="${speakerId}">
            <h4 class="speaker-title">
                <span class="collapse-icon">▶️</span>
                Speaker ${speaker.toUpperCase()}
            </h4>
        </div>
        <div class="speaker-content" id="${speakerId}-content">
            <div class="speaker-audio-grid" id="${speakerId}-audio-grid">
                <!-- Audio tracks will be dynamically generated here -->
            </div>
            <div class="compact-audio-controls">
                <button class="btn-compact" id="play-all-${speakerId}-btn">▶️ Play All</button>
                <button class="btn-compact" id="download-${speakerId}-btn">📥 Download All</button>
            </div>
        </div>
    `;

    return section;
}

// Initialize collapsible sections
function initializeCollapsibleSections() {
    // Dataset headers
    const datasetHeaders = document.querySelectorAll('.dataset-header');
    datasetHeaders.forEach(header => {
        header.addEventListener('click', function() {
            const dataset = this.getAttribute('data-dataset');
            toggleDatasetSection(dataset);
        });
    });

    // Speaker headers
    const speakerHeaders = document.querySelectorAll('.speaker-header');
    speakerHeaders.forEach(header => {
        header.addEventListener('click', function(e) {
            e.stopPropagation();
            const speakerId = this.getAttribute('data-speaker-id');
            toggleSpeakerSection(speakerId);
        });
    });
}

// Toggle dataset section expansion
function toggleDatasetSection(dataset) {
    const header = document.querySelector(`[data-dataset="${dataset}"]`);
    const content = document.getElementById(`${dataset.toLowerCase().replace('-', '-')}-content`);

    if (!header || !content) return;

    const isExpanded = header.classList.contains('expanded');

    if (isExpanded) {
        // Collapse
        header.classList.remove('expanded');
        content.classList.remove('expanded');

        // Collapse all speaker sections within
        const speakerSections = content.querySelectorAll('.speaker-section');
        speakerSections.forEach(section => {
            const speakerHeader = section.querySelector('.speaker-header');
            const speakerContent = section.querySelector('.speaker-content');
            speakerHeader.classList.remove('expanded');
            speakerContent.classList.remove('expanded');
        });
    } else {
        // Expand
        header.classList.add('expanded');
        content.classList.add('expanded');

        // Load audio for the first time if needed
        const speakerSections = content.querySelectorAll('.speaker-section');
        speakerSections.forEach((section, index) => {
            const speaker = section.getAttribute('data-speaker');
            const speakerId = `${dataset.toLowerCase().replace('-', '-')}-${speaker}`;
            const audioGrid = document.getElementById(`${speakerId}-audio-grid`);

            // Only load audio if this is the first expansion and grid is empty
            if (audioGrid && audioGrid.children.length === 0) {
                loadEARSAudioForSpeaker(dataset, speaker, speakerId);
            }
        });
    }
}

// Toggle speaker section expansion
function toggleSpeakerSection(speakerId) {
    const header = document.querySelector(`[data-speaker-id="${speakerId}"]`);
    const content = document.getElementById(`${speakerId}-content`);

    if (!header || !content) return;

    const isExpanded = header.classList.contains('expanded');

    if (isExpanded) {
        // Collapse
        header.classList.remove('expanded');
        content.classList.remove('expanded');
    } else {
        // Expand
        header.classList.add('expanded');
        content.classList.add('expanded');

        // Load audio if needed
        const audioGrid = document.getElementById(`${speakerId}-audio-grid`);
        if (audioGrid && audioGrid.children.length === 0) {
            const [dataset, speaker] = speakerId.split('-');
            loadEARSAudioForSpeaker(dataset, speaker, speakerId);
        }
    }
}

// Load EARS audio for a specific speaker
async function loadEARSAudioForSpeaker(dataset, speaker, speakerId) {
    const audioGrid = document.getElementById(`${speakerId}-audio-grid`);
    if (!audioGrid) return;

    // Clear existing content
    audioGrid.innerHTML = '';

    // Sort methods by priority
    const sortedMethods = [...earsAudioConfig.methods].sort((a, b) => a.priority - b.priority);

    // Create audio tracks for each method
    sortedMethods.forEach(method => {
        const track = createEARSAudioTrack(method, dataset, speaker, speakerId);
        audioGrid.appendChild(track);
    });

    // Load audio files
    await loadEARSAudioFiles(dataset, speaker, speakerId);

    // Initialize controls for this speaker
    initializeSpeakerControls(speakerId);
}

// Create EARS audio track
function createEARSAudioTrack(method, dataset, speaker, speakerId) {
    const track = document.createElement('div');
    track.className = `wham-audio-track ${method.id}`;
    track.setAttribute('data-method', method.id);
    track.setAttribute('data-dataset', dataset);
    track.setAttribute('data-speaker', speaker);

    // Add special classes for our method and ground truth
    if (method.id.includes('LAFUFU')) {
        track.classList.add('ours');
    } else if (method.id === 'clean') {
        track.classList.add('ground-truth');
    }

    const audioId = `${speakerId}-${method.id}`;

    track.innerHTML = `
        <div class="info-waveform-column">
            <div class="method-label-row">
                <div class="method-name">
                    ${method.name}
                    ${method.id.includes('LAFUFU') ? `<span class="method-badge ${method.badge}">${method.badgeText}</span>` : ''}
                </div>
            </div>
            <div class="method-controls-row">
                <div class="wham-audio-controls">
                    <button class="wham-play-btn" id="play-${audioId}" data-audio="${audioId}">
                        <span class="play-icon">▶️</span>
                    </button>
                    <div class="wham-audio-info">
                        <div class="wham-audio-duration" id="duration-${audioId}">Loading...</div>
                    </div>
                </div>
            </div>
            <div class="waveform-section">
                <div class="wham-waveform-container">
                    <canvas class="wham-waveform-canvas" id="waveform-${audioId}" width="400" height="55"></canvas>
                    <div class="audio-progress" id="progress-${audioId}" style="width: 0%;"></div>
                </div>
            </div>
        </div>

        <div class="spectrogram-column">
            <div class="wham-spectrogram-container">
                <canvas class="wham-spectrogram-canvas" id="spectrogram-${audioId}" width="1800" height="173"></canvas>
            </div>
        </div>
    `;

    return track;
}

// Load EARS audio files
async function loadEARSAudioFiles(dataset, speaker, speakerId) {
    try {
        // Initialize audio context if not already done
        if (!audioContext) {
            audioContext = new (window.AudioContext || window.webkitAudioContext)();
        }

        // Load audio files for each method
        for (const method of earsAudioConfig.methods) {
            const audioId = `${speakerId}-${method.id}`;
            const filePath = `data/examples/${dataset}/${method.id}/${speaker}/`;

            try {
                // Show loading state
                const track = document.querySelector(`[data-method="${method.id}"][data-dataset="${dataset}"][data-speaker="${speaker}"]`);
                if (track) {
                    track.classList.add('loading');
                }

                // Find the audio file in the directory
                const fileName = await findAudioFile(filePath);
                if (!fileName) {
                    throw new Error(`No audio file found in ${filePath}`);
                }

                const fullFilePath = filePath + fileName;

                // Load and decode audio file
                const response = await fetch(fullFilePath);
                if (!response.ok) {
                    throw new Error(`Failed to load ${fullFilePath}: ${response.status}`);
                }

                const arrayBuffer = await response.arrayBuffer();
                const audioBuffer = await audioContext.decodeAudioData(arrayBuffer);

                // Store audio buffer
                audioBuffers[audioId] = audioBuffer;

                // Create audio element for playback
                const audioElement = new Audio(fullFilePath);
                audioElements[audioId] = audioElement;

                // Update duration display
                const duration = audioBuffer.duration;
                const durationElement = document.getElementById(`duration-${audioId}`);
                if (durationElement) {
                    durationElement.textContent = formatDuration(duration);
                }

                // Generate visualizations
                await generateWaveform(audioId, audioBuffer);
                await generateSpectrogram(audioId, audioBuffer);

                // Remove loading state
                if (track) {
                    track.classList.remove('loading');
                }

                // Add play button event listener
                const playButton = document.getElementById(`play-${audioId}`);
                if (playButton) {
                    playButton.addEventListener('click', () => toggleWHAMAudio(audioId));
                }

            } catch (error) {
                console.error(`Error loading audio for ${method.id}:`, error);

                // Show error state
                const durationElement = document.getElementById(`duration-${audioId}`);
                if (durationElement) {
                    durationElement.textContent = 'Error';
                    durationElement.style.color = '#ef4444';
                }

                // Remove loading state
                const track = document.querySelector(`[data-method="${method.id}"][data-dataset="${dataset}"][data-speaker="${speaker}"]`);
                if (track) {
                    track.classList.remove('loading');
                }
            }
        }

    } catch (error) {
        console.error('Error loading EARS audio files:', error);
    }
}

// Find audio file in directory
async function findAudioFile(directoryPath) {
    try {
        // List of possible audio files to look for
        const possibleFiles = [
            '00007.wav', '00015.wav', '00002.wav', '00018.wav',
            '00007_1.79.wav', '00015_0.29.wav', '00002_0.68.wav', '00018_1.13.wav',
            '00007_0.4dB.wav', '00015_-1.5dB.wav', '00002_-1.9dB.wav', '00018_0.7dB.wav'
        ];

        // Try each possible file
        for (const fileName of possibleFiles) {
            try {
                const response = await fetch(directoryPath + fileName, { method: 'HEAD' });
                if (response.ok) {
                    return fileName;
                }
            } catch (error) {
                // Continue to next file
            }
        }

        return null;
    } catch (error) {
        console.error('Error finding audio file:', error);
        return null;
    }
}

// Initialize controls for a specific speaker
function initializeSpeakerControls(speakerId) {
    // Play All button
    const playAllBtn = document.getElementById(`play-all-${speakerId}-btn`);
    if (playAllBtn) {
        playAllBtn.addEventListener('click', () => toggleSequentialPlaybackForSpeaker(speakerId));
    }

    // Download All button
    const downloadAllBtn = document.getElementById(`download-${speakerId}-btn`);
    if (downloadAllBtn) {
        downloadAllBtn.addEventListener('click', () => downloadAllAudioForSpeaker(speakerId));
    }
}

// Toggle sequential playback for specific speaker
async function toggleSequentialPlaybackForSpeaker(speakerId) {
    const button = document.getElementById(`play-all-${speakerId}-btn`);

    if (sequentialPlayback) {
        // Stop sequential playback
        sequentialPlayback = false;
        button.innerHTML = '▶️ Play All';
        button.classList.remove('playing');

        // Stop all audio
        Object.keys(isPlaying).forEach(id => {
            if (isPlaying[id]) {
                toggleWHAMAudio(id);
            }
        });
    } else {
        // Start sequential playback
        sequentialPlayback = true;
        button.innerHTML = '⏸️ Stop Sequential';
        button.classList.add('playing');

        await playSequentiallyForSpeaker(speakerId);
    }
}

// Play audio methods sequentially for specific speaker
async function playSequentiallyForSpeaker(speakerId) {
    if (!sequentialPlayback) return;

    const sortedMethods = [...earsAudioConfig.methods].sort((a, b) => a.priority - b.priority);

    for (const method of sortedMethods) {
        if (!sequentialPlayback) break;

        const audioId = `${speakerId}-${method.id}`;
        const audioElement = audioElements[audioId];

        if (audioElement && !isPlaying[audioId]) {
            toggleWHAMAudio(audioId);

            // Wait for audio to finish
            await new Promise(resolve => {
                audioElement.onended = resolve;

                // Also resolve if sequential playback is stopped
                const checkInterval = setInterval(() => {
                    if (!sequentialPlayback || !isPlaying[audioId]) {
                        clearInterval(checkInterval);
                        resolve();
                    }
                }, 100);
            });
        }
    }

    // Reset sequential playback
    sequentialPlayback = false;
    const button = document.getElementById(`play-all-${speakerId}-btn`);
    if (button) {
        button.innerHTML = '▶️ Play All';
        button.classList.remove('playing');
    }
}

// Download all audio files for specific speaker
async function downloadAllAudioForSpeaker(speakerId) {
    const button = document.getElementById(`download-${speakerId}-btn`);
    const originalText = button.innerHTML;

    button.innerHTML = '⏳ Preparing...';
    button.disabled = true;

    try {
        const [dataset, speaker] = speakerId.split('-');
        const sortedMethods = [...earsAudioConfig.methods].sort((a, b) => a.priority - b.priority);

        const downloadPromises = sortedMethods.map(async method => {
            const filePath = `data/examples/${dataset}/${method.id}/${speaker}/`;
            const fileName = await findAudioFile(filePath);

            if (fileName) {
                const fullFilePath = filePath + fileName;
                try {
                    const response = await fetch(fullFilePath);
                    const blob = await response.blob();
                    const url = URL.createObjectURL(blob);

                    const a = document.createElement('a');
                    a.href = url;
                    a.download = `${dataset}_${speaker}_${method.id}_${fileName}`;
                    document.body.appendChild(a);
                    a.click();
                    document.body.removeChild(a);

                    URL.revokeObjectURL(url);
                } catch (error) {
                    console.error(`Failed to download ${fileName}:`, error);
                }
            }
        });

        await Promise.all(downloadPromises);

        button.innerHTML = '✅ Downloaded!';
        setTimeout(() => {
            button.innerHTML = originalText;
            button.disabled = false;
        }, 2000);
    } catch (error) {
        console.error('Download failed:', error);
        button.innerHTML = '❌ Download Failed';
        setTimeout(() => {
            button.innerHTML = originalText;
            button.disabled = false;
        }, 2000);
    }
}

// Service Worker registration for offline support (optional)
if ('serviceWorker' in navigator) {
    window.addEventListener('load', () => {
        navigator.serviceWorker.register('/sw.js')
            .then(registration => {
                console.log('SW registered: ', registration);
            })
            .catch(registrationError => {
                console.log('SW registration failed: ', registrationError);
            });
    });
}
