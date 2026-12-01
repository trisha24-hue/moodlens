// MoodLens JavaScript Dashboard Logic

// Mapping of emotions to their corresponding emojis
const EMOJIS = {
    "Happy": "😊",
    "Sad": "😢",
    "Angry": "😠",
    "Fear": "😨",
    "Disgust": "🤢",
    "Surprise": "😲",
    "Neutral": "😐"
};

// Global variables
let currentEmotionState = null;
let chartInstance = null;
const emotionCounts = {
    "Happy": 0,
    "Sad": 0,
    "Angry": 0,
    "Fear": 0,
    "Disgust": 0,
    "Surprise": 0,
    "Neutral": 0
};

// Document elements
const docRoot = document.documentElement;
const elEmoji = document.getElementById("emotion-emoji");
const elName = document.getElementById("emotion-name");
const elConfidenceText = document.getElementById("confidence-percentage");
const elConfidenceFill = document.getElementById("confidence-fill");
const elConfidenceBadge = document.getElementById("confidence-badge");
const elPhrase = document.getElementById("phrase-text");
const elTip = document.getElementById("tip-text");
const elSpotifyWrapper = document.getElementById("spotify-embed-wrapper");
const elLinkSpotify = document.getElementById("lnk-spotify");
const elLinkYoutube = document.getElementById("lnk-youtube");
const elBreathingWrapper = document.getElementById("breathing-guide-wrapper");
const elBreathingInstruction = document.getElementById("breathing-instruction");
const elHistoryList = document.getElementById("history-list");
const ttsToggle = document.getElementById("tts-toggle");

// Tabs Toggle Logic
document.addEventListener("DOMContentLoaded", () => {
    initTabs();
    initChart();
    
    // Start Polling API state
    pollState();
    setInterval(pollState, 1000); // Poll once per second to conserve resources but keep it responsive
    
    // Setup Snapshot handler
    document.getElementById("btn-snapshot").addEventListener("click", () => {
        window.location.href = '/api/snapshot';
    });

    // Start Breathing guide text synchronization
    initBreathingTextCycle();
});

function initTabs() {
    const tabBtns = document.querySelectorAll(".tab-btn");
    const tabContents = document.querySelectorAll(".tab-content");

    tabBtns.forEach(btn => {
        btn.addEventListener("click", () => {
            const targetTab = btn.getAttribute("data-tab");
            
            // Remove active classes
            tabBtns.forEach(b => b.classList.remove("active"));
            tabContents.forEach(c => c.classList.remove("active"));
            
            // Add active classes to selected
            btn.classList.add("active");
            document.getElementById(targetTab).classList.add("active");
            
            // Style active tab border/text color matching current theme
            if (currentEmotionState) {
                btn.style.color = currentEmotionState.color;
            }
        });
    });
}

function initChart() {
    const ctx = document.getElementById('emotionChart').getContext('2d');
    
    // Emotion labels and colors
    const labels = Object.keys(emotionCounts);
    const backgroundColors = [
        '#FBBF24', // Happy
        '#60A5FA', // Sad
        '#EF4444', // Angry
        '#A78BFA', // Fear
        '#10B981', // Disgust
        '#22D3EE', // Surprise
        '#9CA3AF'  // Neutral
    ];

    chartInstance = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Duration (seconds)',
                data: labels.map(label => emotionCounts[label]),
                backgroundColor: backgroundColors,
                borderWidth: 0,
                borderRadius: 4
            }]
        },
        options: {
            indexAxis: 'y', // Horizontal bar chart
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            return `${context.dataset.label}: ${context.raw}s`;
                        }
                    }
                }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { color: '#9CA3AF', precision: 0 }
                },
                y: {
                    grid: { display: false },
                    ticks: { color: '#F3F4F6' }
                }
            }
        }
    });
}

// Fetch current facial detection state from Flask API
async function pollState() {
    try {
        const response = await fetch('/api/state');
        if (!response.ok) return;
        
        const data = await response.json();
        
        // Update Stats Counters (increment count for the active emotion)
        if (data.emotion && emotionCounts[data.emotion] !== undefined) {
            emotionCounts[data.emotion] += 1;
            updateChart();
        }

        // Check if emotion has changed to handle triggers
        const hasEmotionChanged = !currentEmotionState || (currentEmotionState.emotion !== data.emotion);
        currentEmotionState = data;

        // Update Dashboard Elements
        updateDashboard(data, hasEmotionChanged);
        
    } catch (error) {
        console.error("Error polling state:", error);
    }
}

function updateDashboard(data, isNewEmotion) {
    // 1. Update text fields
    elEmoji.textContent = EMOJIS[data.emotion] || "😐";
    elName.textContent = data.emotion;
    elConfidenceText.textContent = `${data.confidence}%`;
    elConfidenceFill.style.width = `${data.confidence}%`;
    elConfidenceBadge.textContent = `${data.confidence}% Match`;
    elPhrase.textContent = data.phrase;
    elTip.textContent = data.tip;

    // 2. Set dynamic theme colors (glow details)
    docRoot.style.setProperty('--mood-color', data.color);
    docRoot.style.setProperty('--mood-glow', `${data.color}25`); // 15% opacity hex
    
    // Highlight the active tab button
    const activeTabBtn = document.querySelector(".tab-btn.active");
    if (activeTabBtn) {
        activeTabBtn.style.color = data.color;
        activeTabBtn.style.background = `${data.color}15`; // 8% opacity bg
    }

    // 3. Handle Emotion Change triggers
    if (isNewEmotion) {
        // Update Spotify Player iframe & link buttons
        updateSpotifyPlayer(data.spotify_id);
        elLinkSpotify.href = data.spotify_url;
        elLinkYoutube.href = data.youtube_url;
        
        // Push to History Timeline
        addToHistoryLog(data.emotion);
        
        // Trigger breathing exercise display
        if (data.emotion === "Angry" || data.emotion === "Fear") {
            elBreathingWrapper.classList.add("active");
        } else {
            elBreathingWrapper.classList.remove("active");
        }

        // Trigger Text-to-Speech if toggled
        if (ttsToggle.checked) {
            speakText(data.phrase);
        }
    }
}

function updateSpotifyPlayer(spotifyId) {
    const embedUrl = `https://open.spotify.com/embed/track/${spotifyId}?utm_source=generator`;
    
    elSpotifyWrapper.innerHTML = `
        <iframe 
            src="${embedUrl}" 
            width="100%" 
            height="80" 
            frameBorder="0" 
            allowfullscreen="" 
            allow="autoplay; clipboard-write; encrypted-media; fullscreen; picture-in-picture" 
            loading="lazy">
        </iframe>
    `;
}

function addToHistoryLog(emotion) {
    // Get timestamp
    const now = new Date();
    const timeStr = now.toTimeString().split(' ')[0]; // HH:MM:SS
    
    // Remove placeholder item if it exists
    const placeholder = elHistoryList.querySelector(".placeholder-item");
    if (placeholder) {
        placeholder.remove();
    }
    
    // Create new list item
    const li = document.createElement("li");
    li.className = "history-item";
    
    // Get emoji & suggestion summary
    const emoji = EMOJIS[emotion] || "😐";
    const songName = currentEmotionState ? `${currentEmotionState.song} (${currentEmotionState.artist})` : "";
    
    li.innerHTML = `
        <span class="time">${timeStr}</span>
        <span class="mood" style="color: ${currentEmotionState.color}">${emoji} ${emotion}</span>
        <span class="details">Suggested: "${songName}"</span>
    `;
    
    // Insert at the top of the history list
    elHistoryList.insertBefore(li, elHistoryList.firstChild);
    
    // Limit log size to 20 items to keep layout tidy
    while (elHistoryList.children.length > 20) {
        elHistoryList.lastChild.remove();
    }
}

function updateChart() {
    if (!chartInstance) return;
    
    // Re-map dataset array
    chartInstance.data.datasets[0].data = Object.keys(emotionCounts).map(
        label => emotionCounts[label]
    );
    chartInstance.update('none'); // Update without animation to prevent flicker
}

// Speech Synthesis (Text-to-Speech)
function speakText(text) {
    if (!('speechSynthesis' in window)) return;
    
    // Cancel active speech
    window.speechSynthesis.cancel();
    
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.rate = 1.0;
    utterance.pitch = 1.05;
    
    // Choose a pleasant female English voice if possible
    const voices = window.speechSynthesis.getVoices();
    const englishVoice = voices.find(voice => 
        voice.lang.startsWith('en') && voice.name.toLowerCase().includes('google')
    ) || voices.find(voice => 
        voice.lang.startsWith('en') && voice.name.toLowerCase().includes('zira')
    ) || voices.find(voice => 
        voice.lang.startsWith('en')
    );
    
    if (englishVoice) {
        utterance.voice = englishVoice;
    }
    
    window.speechSynthesis.speak(utterance);
}

// Synchronize breathing helper text loop (16 seconds cycle: 4s inhale, 4s hold, 4s exhale, 4s hold)
function initBreathingTextCycle() {
    const cycle = () => {
        if (elBreathingWrapper.classList.contains("active")) {
            elBreathingInstruction.textContent = "Breathe In";
            
            setTimeout(() => {
                if (elBreathingWrapper.classList.contains("active")) {
                    elBreathingInstruction.textContent = "Hold";
                }
            }, 4000);
            
            setTimeout(() => {
                if (elBreathingWrapper.classList.contains("active")) {
                    elBreathingInstruction.textContent = "Breathe Out";
                }
            }, 8000);
            
            setTimeout(() => {
                if (elBreathingWrapper.classList.contains("active")) {
                    elBreathingInstruction.textContent = "Hold";
                }
            }, 12000);
        } else {
            elBreathingInstruction.textContent = "Relax";
        }
    };
    
    cycle();
    setInterval(cycle, 16000);
}
