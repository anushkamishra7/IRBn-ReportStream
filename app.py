import streamlit as st
import pandas as pd
import re
from io import BytesIO
from datetime import datetime
import json
from typing import Dict, List, Tuple, Optional
import time
import numpy as np
from collections import Counter
import hashlib

# AI/ML Libraries that work on Streamlit Cloud
try:
    from sentence_transformers import SentenceTransformer
    import spacy
    from transformers import pipeline, AutoTokenizer, AutoModel
    import torch
    ADVANCED_AI_AVAILABLE = True
except ImportError:
    ADVANCED_AI_AVAILABLE = False

# Streamlined Configuration
st.set_page_config(
    page_title="HP Police ReportStream Pro AI",
    page_icon="🚔",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced CSS with AI indicators
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .main-header {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
        margin: -1rem -1rem 2rem -1rem;
        border-radius: 0 0 20px 20px;
        color: white;
    }
    
    .main-title {
        font-size: 3rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        text-shadow: 0 2px 4px rgba(0,0,0,0.3);
    }
    
    .main-subtitle {
        font-size: 1.2rem;
        opacity: 0.9;
        margin-bottom: 1rem;
    }
    
    .badge-container {
        display: flex;
        justify-content: center;
        gap: 1rem;
        flex-wrap: wrap;
    }
    
    .badge {
        background: rgba(255,255,255,0.2);
        backdrop-filter: blur(10px);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 25px;
        font-weight: 500;
        font-size: 0.9rem;
        border: 1px solid rgba(255,255,255,0.1);
    }
    
    .ai-badge {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        animation: pulse 2s infinite;
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.8; }
    }
    
    .section-card {
        background: white;
        border-radius: 15px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        border: 1px solid #e5e7eb;
        margin: 1rem 0;
    }
    
    .ai-section-card {
        background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%);
        border: 2px solid #10b981;
    }
    
    .field-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        transition: all 0.2s ease;
    }
    
    .field-card:hover {
        border-color: #3b82f6;
        box-shadow: 0 2px 8px rgba(59, 130, 246, 0.1);
    }
    
    .ai-enhanced-field {
        border-left: 4px solid #10b981;
        background: linear-gradient(135deg, #f0fdf4 0%, #ffffff 100%);
    }
    
    .field-label {
        font-weight: 600;
        color: #1e40af;
        margin-bottom: 0.5rem;
        font-size: 0.95rem;
    }
    
    .field-value {
        color: #374151;
        font-size: 0.9rem;
        line-height: 1.4;
        background: white;
        padding: 0.5rem;
        border-radius: 6px;
        border: 1px solid #d1d5db;
    }
    
    .confidence-indicator {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-left: 0.5rem;
    }
    
    .confidence-high {
        background: #dcfce7;
        color: #166534;
    }
    
    .confidence-medium {
        background: #fef3c7;
        color: #92400e;
    }
    
    .confidence-low {
        background: #fee2e2;
        color: #991b1b;
    }
    
    .stats-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 1rem;
        margin: 1rem 0;
    }
    
    .stat-card {
        text-align: center;
        padding: 1.5rem;
        background: linear-gradient(135deg, #eff6ff 0%, #dbeafe 100%);
        border-radius: 12px;
        border: 1px solid #3b82f6;
    }
    
    .ai-stat-card {
        background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%);
        border: 1px solid #10b981;
    }
    
    .stat-value {
        font-size: 2rem;
        font-weight: 700;
        color: #1e40af;
        margin-bottom: 0.5rem;
    }
    
    .ai-stat-value {
        color: #059669;
    }
    
    .stat-label {
        color: #1e40af;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .template-preview {
        background: #f1f5f9;
        border: 1px solid #cbd5e1;
        border-radius: 8px;
        padding: 1rem;
        font-family: 'Monaco', monospace;
        font-size: 0.85rem;
        overflow-x: auto;
        white-space: pre-wrap;
    }
    
    .success-message {
        background: #dcfce7;
        color: #166534;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #bbf7d0;
        margin: 1rem 0;
    }
    
    .ai-success-message {
        background: linear-gradient(135deg, #dcfce7 0%, #bbf7d0 100%);
        border: 2px solid #10b981;
    }
    
    .warning-message {
        background: #fef3c7;
        color: #92400e;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #fde68a;
        margin: 1rem 0;
    }
    
    .ai-processing {
        background: linear-gradient(135deg, #ede9fe 0%, #ddd6fe 100%);
        color: #6b21a8;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #c4b5fd;
        margin: 1rem 0;
        text-align: center;
    }
    
    .footer {
        text-align: center;
        padding: 2rem;
        background: #f8fafc;
        border-radius: 15px;
        margin-top: 3rem;
        color: #64748b;
        border: 1px solid #e2e8f0;
    }
    
    /* Mobile Responsive */
    @media (max-width: 768px) {
        .main-title {
            font-size: 2rem;
        }
        .main-subtitle {
            font-size: 1rem;
        }
        .badge-container {
            flex-direction: column;
            align-items: center;
        }
        .stats-grid {
            grid-template-columns: 1fr 1fr;
        }
    }
    </style>
""", unsafe_allow_html=True)

# AI Model Management Class
class AIModelManager:
    def __init__(self):
        self.models = {}
        self.model_status = {}
        self.initialize_models()
    
    @st.cache_resource
    def initialize_models(_self):
        """Initialize AI models with caching"""
        models = {}
        status = {}
        
        try:
            # Sentence Transformer for semantic similarity
            if ADVANCED_AI_AVAILABLE:
                models['sentence_transformer'] = SentenceTransformer('all-MiniLM-L6-v2')
                status['sentence_transformer'] = "✅ Active"
            else:
                status['sentence_transformer'] = "❌ Not Available"
        except Exception as e:
            status['sentence_transformer'] = f"❌ Error: {str(e)[:50]}"
        
        try:
            # NER Pipeline for entity extraction
            if ADVANCED_AI_AVAILABLE:
                models['ner_pipeline'] = pipeline("ner", 
                    model="dbmdz/bert-large-cased-finetuned-conll03-english",
                    aggregation_strategy="simple")
                status['ner_pipeline'] = "✅ Active"
            else:
                status['ner_pipeline'] = "❌ Not Available"
        except Exception as e:
            status['ner_pipeline'] = f"❌ Error: {str(e)[:50]}"
        
        try:
            # Text Classification for report validation
            if ADVANCED_AI_AVAILABLE:
                models['text_classifier'] = pipeline("text-classification",
                    model="microsoft/DialoGPT-medium")
                status['text_classifier'] = "✅ Active"
            else:
                status['text_classifier'] = "❌ Not Available"
        except Exception as e:
            status['text_classifier'] = f"❌ Limited: {str(e)[:50]}"
        
        return models, status
    
    def get_semantic_similarity(self, text1: str, text2: str) -> float:
        """Calculate semantic similarity between texts"""
        try:
            if 'sentence_transformer' in self.models:
                embeddings = self.models['sentence_transformer'].encode([text1, text2])
                similarity = np.dot(embeddings[0], embeddings[1]) / (
                    np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
                )
                return float(similarity)
        except Exception:
            pass
        return 0.0
    
    def extract_entities(self, text: str) -> List[Dict]:
        """Extract named entities from text"""
        try:
            if 'ner_pipeline' in self.models:
                entities = self.models['ner_pipeline'](text)
                return entities
        except Exception:
            pass
        return []
    
    def validate_report_structure(self, text: str) -> Dict:
        """Validate if text follows HP Police report structure"""
        validation_score = 0
        validation_details = []
        
        # Check for key sections
        required_sections = [
            r"name\s+of\s+(?:irbn|bn)",
            r"reserves?\s+deployed",
            r"districts?\s+where\s+force\s+deployed",
            r"stay\s+arrangement",
            r"messing\s+arrangements?",
            r"disciplinary\s+issues?",
            r"welfare\s+initiative"
        ]
        
        for section in required_sections:
            if re.search(section, text, re.IGNORECASE):
                validation_score += 1
                validation_details.append(f"✅ Found: {section.replace('\\s+', ' ')}")
            else:
                validation_details.append(f"❌ Missing: {section.replace('\\s+', ' ')}")
        
        return {
            'score': validation_score / len(required_sections),
            'details': validation_details,
            'total_sections': len(required_sections),
            'found_sections': validation_score
        }

# Initialize AI Manager
@st.cache_resource
def get_ai_manager():
    return AIModelManager()

# Initialize session state
if 'report_data' not in st.session_state:
    st.session_state['report_data'] = []
if 'extraction_stats' not in st.session_state:
    st.session_state['extraction_stats'] = {
        'total_extractions': 0,
        'successful_extractions': 0,
        'fields_extracted': 0,
        'processing_times': [],
        'ai_enhanced_extractions': 0,
        'confidence_scores': []
    }
if 'ai_insights' not in st.session_state:
    st.session_state['ai_insights'] = []

# Header with AI indicators
ai_manager = get_ai_manager()
ai_status = "🤖 AI Enhanced" if ADVANCED_AI_AVAILABLE else "⚡ Standard Mode"

st.markdown(f"""
    <div class="main-header">
        <div class="main-title">🚔 HP Police ReportStream Pro AI</div>
        <div class="main-subtitle">IRBn/Bn Report Processing System with Advanced AI</div>
        <div class="badge-container">
            <span class="badge">Himachal Pradesh Police</span>
            <span class="badge">IRBn/Bn Reports</span>
            <span class="badge ai-badge">{ai_status}</span>
            <span class="badge">Smart Processing</span>
        </div>
    </div>
""", unsafe_allow_html=True)

# HP Police Template Configuration
HP_TEMPLATE_FIELDS = [
    "Name of IRBn/Bn",
    "Reserves Deployed (District / Strength / Duration / In-Charge)",
    "Districts where force deployed",
    "Stay Arrangement / Bathrooms (Quality)",
    "Messing Arrangements",
    "CO's last Interaction with SP",
    "Disciplinary Issues",
    "Reserves Detained",
    "Training",
    "Welfare Initiative in Last 24 Hrs",
    "Reserves Available in Bn",
    "Issue for AP&T / PHQ"
]

# Enhanced field patterns with AI-optimized templates
FIELD_PATTERNS = {
    0: [  # Name of IRBn/Bn
        r"name\s+of\s+(?:irbn|bn)[:\s]*([^\n\r]{10,100})",
        r"(?:^|\n)\s*([^.\n]*(?:hpap|armed\s+police)[^.\n]*bn[^.\n]*)",
        r"battalion[:\s]*([^\n\r]{10,80})",
        r"(\d+(?:st|nd|rd|th)?\s+hpap\s+bn[^.\n\r]*)"
    ],
    1: [  # Reserves Deployed
        r"reserves?\s+deployed[:\s]*([^\n]{30,400})",
        r"deployment[:\s]*([^\n]{25,350})",
        r"district[:\s/]*strength[:\s/]*duration[:\s]*([^\n]{30,300})"
    ],
    2: [  # Districts where force deployed
        r"districts?\s+where\s+force\s+deployed[:\s]*([^\n]{5,100})",
        r"deployment\s+(?:areas?|districts?)[:\s]*([^\n]{5,80})",
        r"operational\s+districts?[:\s]*([^\n]{5,70})"
    ],
    3: [  # Stay Arrangement / Bathrooms
        r"stay\s+arrangement[s]?[:\s/]*bathrooms?[:\s]*\(?quality\)?[:\s]*([^\n]{10,150})",
        r"accommodation[:\s]*([^\n]{10,120})",
        r"(?:stay|accommodation)[:\s]*([^\n]{10,100})"
    ],
    4: [  # Messing Arrangements
        r"messing\s+arrangements?[:\s]*([^\n]{5,120})",
        r"mess\s+(?:at|arrangements?)[:\s]*([^\n]{5,100})",
        r"food\s+arrangements?[:\s]*([^\n]{5,80})"
    ],
    5: [  # CO's last Interaction with SP
        r"co['\']?s\s+last\s+interaction\s+with\s+sp[:\s]*([^\n]{5,50})",
        r"last\s+interaction\s+with\s+sp[:\s]*([^\n]{5,40})",
        r"(\d{1,2}[.\-/]\d{1,2}[.\-/]\d{2,4})"
    ],
    6: [  # Disciplinary Issues
        r"disciplinary\s+issues?[:\s]*([^\n]{3,120})",
        r"misconduct[:\s]*([^\n]{3,100})",
        r"(?:nil|none|no\s+issues?)"
    ],
    7: [  # Reserves Detained
        r"reserves?\s+detained[:\s]*([^\n]{3,80})",
        r"detained\s+reserves?[:\s]*([^\n]{3,70})",
        r"(?:nil|none|no\s+(?:detention|arrests?))"
    ],
    8: [  # Training
        r"training[:\s]*([^\n]{3,120})",
        r"(?:drill|exercise|training\s+program)[:\s]*([^\n]{3,100})",
        r"(?:nil|none|no\s+training)"
    ],
    9: [  # Welfare Initiative in Last 24 Hrs
        r"welfare\s+initiative\s+in\s+last\s+24\s+hrs?[:\s]*([^\n]{3,150})",
        r"welfare\s+initiative[:\s]*([^\n]{3,120})",
        r"(?:nil|none|no\s+welfare)"
    ],
    10: [  # Reserves Available in Bn
        r"reserves?\s+available\s+in\s+bn[:\s]*([^\n]{5,80})",
        r"available\s+(?:reserves?|strength)[:\s]*([^\n]{5,70})",
        r"(\d+\s+reserves?[^\n]*)"
    ],
    11: [  # Issue for AP&T / PHQ
        r"issue\s+for\s+ap&t[:\s/]*phq[:\s]*([^\n]{3,120})",
        r"(?:ap&t|phq)\s+(?:issues?|attention)[:\s]*([^\n]{3,100})",
        r"(?:nil|none|no\s+issues?)"
    ]
}

# Standard template
HP_STANDARD_TEMPLATE = """Name of IRBn/Bn: <Unit Name, Location>

1. Reserves Deployed (District / Strength / Duration / In-Charge):
   <District: Strength (Rank Name No.) – duty type – duration;>

2. Districts where force deployed: <District1, District2>

3. Stay Arrangement / Bathrooms (Quality): <Location – Quality>

4. Messing Arrangements: <Mess at Location; Mess at Location>

5. CO's last Interaction with SP: <dd.mm.yyyy>

6. Disciplinary Issues: <Nil or detailed description>

7. Reserves Detained: <Nil or details>

8. Training: <Nil or description>

9. Welfare Initiative in Last 24 Hrs: <Nil or description>

10. Reserves Available in Bn: <Number Reserves (details)>

11. Issue for AP&T / PHQ: <Nil or detailed issues>"""

def extract_data_ai_enhanced(text: str, ai_manager: AIModelManager) -> Tuple[List[str], List[float], int, Dict]:
    """AI-enhanced data extraction with confidence scores"""
    start_time = time.time()
    row = [""] * len(HP_TEMPLATE_FIELDS)
    confidence_scores = [0.0] * len(HP_TEMPLATE_FIELDS)
    fields_extracted = 0
    ai_insights = {'entities': [], 'validation': {}, 'suggestions': []}
    
    # Clean text
    clean_text = re.sub(r'\s+', ' ', text.strip())
    clean_text = re.sub(r'[^\w\s\-.:,/()&@]', ' ', clean_text)
    
    # Extract entities using AI
    if ADVANCED_AI_AVAILABLE:
        entities = ai_manager.extract_entities(clean_text)
        ai_insights['entities'] = entities
        
        # Validate report structure
        validation = ai_manager.validate_report_structure(clean_text)
        ai_insights['validation'] = validation
    
    # Enhanced pattern matching with AI similarity
    for field_index, patterns in FIELD_PATTERNS.items():
        best_match = ""
        best_confidence = 0.0
        
        for pattern in patterns:
            try:
                matches = re.finditer(pattern, clean_text, re.IGNORECASE | re.MULTILINE)
                for match in matches:
                    matched_text = match.group(1) if match.groups() else match.group(0)
                    matched_text = matched_text.strip()
                    
                    # Calculate confidence using multiple factors
                    confidence = calculate_confidence(matched_text, field_index, ai_manager)
                    
                    if confidence > best_confidence and len(matched_text) > 2:
                        best_match = matched_text
                        best_confidence = confidence
                        
            except Exception:
                continue
        
        if best_match:
            row[field_index] = best_match
            confidence_scores[field_index] = best_confidence
            fields_extracted += 1
    
    # AI-powered post-processing
    row, confidence_scores = apply_ai_improvements(row, confidence_scores, ai_manager)
    
    # Generate AI suggestions
    ai_insights['suggestions'] = generate_ai_suggestions(row, confidence_scores)
    
    processing_time = time.time() - start_time
    return row, confidence_scores, fields_extracted, ai_insights, processing_time

def calculate_confidence(text: str, field_index: int, ai_manager: AIModelManager) -> float:
    """Calculate confidence score for extracted text"""
    confidence = 0.0
    
    # Length-based confidence
    if len(text) > 5:
        confidence += 0.3
    if len(text) > 20:
        confidence += 0.2
    
    # Pattern-based confidence
    field_keywords = {
        0: ['bn', 'battalion', 'hpap', 'police'],
        1: ['district', 'strength', 'duration', 'deployed'],
        2: ['district', 'force', 'deployed'],
        5: [r'\d{1,2}[.\-/]\d{1,2}[.\-/]\d{2,4}'],  # Date pattern
        6: ['nil', 'disciplinary', 'misconduct'],
        10: ['reserves', 'available', r'\d+']
    }
    
    if field_index in field_keywords:
        for keyword in field_keywords[field_index]:
            if re.search(keyword, text, re.IGNORECASE):
                confidence += 0.1
    
    # AI semantic similarity (if available)
    if ADVANCED_AI_AVAILABLE and field_index < len(HP_TEMPLATE_FIELDS):
        try:
            template_field = HP_TEMPLATE_FIELDS[field_index]
            similarity = ai_manager.get_semantic_similarity(text, template_field)
            confidence += similarity * 0.3
        except Exception:
            pass
    
    return min(confidence, 1.0)

def apply_ai_improvements(row: List[str], confidence_scores: List[float], ai_manager: AIModelManager) -> Tuple[List[str], List[float]]:
    """Apply AI-powered improvements to extracted data"""
    try:
        # Standardize date format (field 5)
        if row[5]:
            date_match = re.search(r'(\d{1,2})[.\-/](\d{1,2})[.\-/](\d{2,4})', row[5])
            if date_match:
                day, month, year = date_match.groups()
                if len(year) == 2:
                    year = '20' + year
                row[5] = f"{day.zfill(2)}.{month.zfill(2)}.{year}"
                confidence_scores[5] = min(confidence_scores[5] + 0.2, 1.0)
        
        # Standardize "Nil" responses
        for i in [6, 7, 8, 11]:
            if row[i] and row[i].lower().strip() in ['nil', 'none', 'no', 'na']:
                row[i] = 'Nil'
                confidence_scores[i] = min(confidence_scores[i] + 0.1, 1.0)
        
        # Clean up districts list (field 2)
        if row[2]:
            districts = re.split(r'[,;]\s*', row[2])
            districts = [d.strip().title() for d in districts if d.strip()]
            if len(districts) > 1:
                row[2] = ', '.join(districts)
                confidence_scores[2] = min(confidence_scores[2] + 0.1, 1.0)
        
        # AI-powered entity enhancement
        if ADVANCED_AI_AVAILABLE:
            entities = ai_manager.extract_entities(' '.join([r for r in row if r]))
            for entity in entities:
                if entity['entity_group'] in ['LOC', 'ORG'] and entity['score'] > 0.8:
                    # Enhance location and organization fields
                    for i, field_val in enumerate(row):
                        if field_val and entity['word'].lower() in field_val.lower():
                            confidence_scores[i] = min(confidence_scores[i] + 0.1, 1.0)
        
    except Exception:
        pass
    
    return row, confidence_scores

def generate_ai_suggestions(row: List[str], confidence_scores: List[float]) -> List[str]:
    """Generate AI-powered suggestions for improvement"""
    suggestions = []
    
    # Low confidence field suggestions
    for i, (field, confidence) in enumerate(zip(row, confidence_scores)):
        if confidence < 0.5 and not field:
            suggestions.append(f"⚠️ Field '{HP_TEMPLATE_FIELDS[i]}' not extracted - check input format")
        elif confidence < 0.3 and field:
            suggestions.append(f"🔍 Field '{HP_TEMPLATE_FIELDS[i]}' has low confidence - verify accuracy")
    
    # Missing critical fields
    critical_fields = [0, 1, 2]  # Name, Reserves Deployed, Districts
    for i in critical_fields:
        if not row[i]:
            suggestions.append(f"❗ Critical field missing: '{HP_TEMPLATE_FIELDS[i]}'")
    
    # Data quality suggestions
    if row[5] and not re.match(r'\d{2}\.\d{2}\.\d{4}', row[5]):
        suggestions.append("📅 Date format should be DD.MM.YYYY")
    
    if not suggestions:
        suggestions.append("✅ All extractions look good! No issues detected.")
    
    return suggestions

def get_confidence_class(confidence: float) -> str:
    """Get CSS class based on confidence score"""
    if confidence >= 0.7:
        return "confidence-high"
    elif confidence >= 0.4:
        return "confidence-medium"
    else:
        return "confidence-low"

def get_confidence_text(confidence: float) -> str:
    """Get confidence text description"""
    if confidence >= 0.7:
        return f"High ({confidence:.1%})"
    elif confidence >= 0.4:
        return f"Medium ({confidence:.1%})"
    else:
        return f"Low ({confidence:.1%})"

def create_excel_report(data: List[List], confidence_data: List[List] = None, filename: str = "hp_police_report.xlsx") -> BytesIO:
    """Create Excel report with confidence scores"""
    output = BytesIO()
    
    try:
        # Create DataFrame
        df = pd.DataFrame(data, columns=HP_TEMPLATE_FIELDS)
        
        if confidence_data:
            confidence_df = pd.DataFrame(confidence_data, 
                columns=[f"{field}_Confidence" for field in HP_TEMPLATE_FIELDS])
            # Combine data and confidence
            combined_df = pd.concat([df, confidence_df], axis=1)
        else:
            combined_df = df
        
        # Write to Excel
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            combined_df.to_excel(writer, sheet_name='HP Police Reports', index=False)
            
            # Add metadata sheet
            metadata = pd.DataFrame({
                'Generated': [datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
                'AI_Enhanced': [ADVANCED_AI_AVAILABLE],
                'Total_Reports': [len(data)],
                'Fields_Per_Report': [len(HP_TEMPLATE_FIELDS)]
            })
            metadata.to_excel(writer, sheet_name='Metadata', index=False)
        
        output.seek(0)
        return output
    except Exception as e:
        st.error(f"Error creating Excel file: {str(e)}")
        return BytesIO()

def main():
    # Sidebar with AI status
    with st.sidebar:
        st.markdown("### 🤖 AI Status")
        models, status = ai_manager.initialize_models()
        
        for model_name, model_status in status.items():
            st.markdown(f"**{model_name.replace('_', ' ').title()}:** {model_status}")
        
        st.markdown("### ⚙️ Configuration")
        
        # AI settings
        enable_ai_enhancement = st.checkbox("Enable AI Enhancement", True, 
            disabled=not ADVANCED_AI_AVAILABLE)
        confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.5)
        
        # Processing settings
        enable_improvements = st.checkbox("Enable Smart Improvements", True)
        case_sensitive = st.checkbox("Case Sensitive Matching", False)
        show_ai_insights = st.checkbox("Show AI Insights", True)
        
        st.markdown("### 📊 Statistics")
        stats = st.session_state['extraction_stats']
        
        # Enhanced stats with AI metrics
        st.markdown(f"""
        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-value">{stats['total_extractions']}</div>
                <div class="stat-label">Total Reports</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{stats['fields_extracted']}</div>
                <div class="stat-label">Fields Extracted</div>
            </div>
            <div class="ai-stat-card">
                <div class="stat-value ai-stat-value">{stats.get('ai_enhanced_extractions', 0)}</div>
                <div class="stat-label">AI Enhanced</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        if stats['processing_times']:
            avg_time = sum(stats['processing_times']) / len(stats['processing_times'])
            st.markdown(f"**Avg Processing Time:** {avg_time:.2f}s")
        
        if stats['confidence_scores']:
            avg_confidence = sum(stats['confidence_scores']) / len(stats['confidence_scores'])
            st.markdown(f"**Avg Confidence:** {avg_confidence:.1%}")
        
        st.markdown("### 🔧 Actions")
        if st.button("🗑️ Clear All Data", type="secondary", use_container_width=True):
            st.session_state['report_data'] = []
            st.session_state['extraction_stats'] = {
                'total_extractions': 0,
                'successful_extractions': 0,
                'fields_extracted': 0,
                'processing_times': [],
                'ai_enhanced_extractions': 0,
                'confidence_scores': []
            }
            st.session_state['ai_insights'] = []
            st.rerun()
        
        if st.button("📊 Export Analytics", use_container_width=True):
            if stats['total_extractions'] > 0:
                analytics_data = {
                    'timestamp': datetime.now().isoformat(),
                    'statistics': stats,
                    'ai_enabled': ADVANCED_AI_AVAILABLE,
                    'total_reports': len(st.session_state['report_data'])
                }
                st.download_button(
                    "Download Analytics JSON",
                    data=json.dumps(analytics_data, indent=2),
                    file_name=f"hp_police_analytics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json"
                )
    
    # Main content
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    
    # AI Model Status Dashboard
    if show_ai_insights:
        with st.expander("🤖 AI Model Dashboard", expanded=False):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("**Sentence Transformer**")
                st.markdown(status.get('sentence_transformer', '❌ Not Available'))
                
            with col2:
                st.markdown("**Named Entity Recognition**")
                st.markdown(status.get('ner_pipeline', '❌ Not Available'))
                
            with col3:
                st.markdown("**Text Classification**")
                st.markdown(status.get('text_classifier', '❌ Not Available'))
            
            if not ADVANCED_AI_AVAILABLE:
                st.warning("⚠️ Advanced AI models not available. Install requirements: `pip install sentence-transformers transformers torch spacy`")
    
    # Template preview
    with st.expander("📋 View HP Police IRBn/Bn Template", expanded=False):
        st.markdown('<div class="template-preview">' + HP_STANDARD_TEMPLATE + '</div>', unsafe_allow_html=True)
    
    st.markdown("### 📝 Report Input")
    
    # Input method selection
    input_method = st.radio(
        "Choose input method:",
        ["Text Input", "File Upload", "Batch Processing"],
        horizontal=True
    )
    
    text_input = ""
    batch_files = []
    
    if input_method == "Text Input":
        text_input = st.text_area(
            "Enter HP Police IRBn/Bn Report Text:",
            height=300,
            placeholder="Name of IRBn/Bn: 1st HPAP BN Junga, Shimla\n\n1. Reserves Deployed (District / Strength / Duration / In-Charge):\nShimla: 25 (HC Ajeet No. 68) – Apple Season duty – till 30.09.2025;\n\n2. Districts where force deployed:\nShimla, Kangra\n\n..."
        )
        
        # Real-time validation
        if text_input.strip() and show_ai_insights:
            validation = ai_manager.validate_report_structure(text_input)
            progress_bar = st.progress(validation['score'])
            st.markdown(f"**Report Structure Score:** {validation['score']:.1%} ({validation['found_sections']}/{validation['total_sections']} sections)")
    
    elif input_method == "File Upload":
        uploaded_file = st.file_uploader(
            "Upload Report File",
            type=['txt', 'docx', 'pdf'],
            help="Upload text file containing HP Police report"
        )
        
        if uploaded_file:
            try:
                if uploaded_file.type == "text/plain":
                    text_input = str(uploaded_file.read(), "utf-8")
                elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
                    # Handle DOCX files (would need python-docx)
                    st.warning("DOCX support requires python-docx package")
                    text_input = str(uploaded_file.read(), "utf-8", errors='ignore')
                else:
                    text_input = str(uploaded_file.read(), "utf-8", errors='ignore')
                
                st.success(f"✅ File uploaded: {uploaded_file.name}")
                
                # AI-powered file analysis
                if text_input and show_ai_insights:
                    validation = ai_manager.validate_report_structure(text_input)
                    st.info(f"📊 Detected {validation['found_sections']}/{validation['total_sections']} standard sections")
                    
            except Exception as e:
                st.error(f"❌ Error reading file: {str(e)}")
    
    else:  # Batch Processing
        batch_files = st.file_uploader(
            "Upload Multiple Report Files",
            type=['txt'],
            accept_multiple_files=True,
            help="Upload multiple text files for batch processing"
        )
        
        if batch_files:
            st.success(f"✅ {len(batch_files)} files uploaded for batch processing")
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Processing
    if text_input.strip() or batch_files:
        col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
        
        with col1:
            process_button_text = "🚀 Process Report" if not batch_files else f"🚀 Process {len(batch_files)} Reports"
            if st.button(process_button_text, type="primary", use_container_width=True):
                files_to_process = [("Manual Input", text_input)] if text_input.strip() else []
                
                if batch_files:
                    for file in batch_files:
                        try:
                            content = str(file.read(), "utf-8")
                            files_to_process.append((file.name, content))
                        except Exception as e:
                            st.error(f"Error reading {file.name}: {str(e)}")
                
                # Process all files
                progress_bar = st.progress(0)
                results_container = st.container()
                
                for idx, (filename, content) in enumerate(files_to_process):
                    with st.spinner(f"Processing {filename}..."):
                        if enable_ai_enhancement and ADVANCED_AI_AVAILABLE:
                            row, confidence_scores, fields_extracted, ai_insights, processing_time = extract_data_ai_enhanced(content, ai_manager)
                            st.session_state['extraction_stats']['ai_enhanced_extractions'] += 1
                            st.session_state['extraction_stats']['confidence_scores'].extend(confidence_scores)
                            st.session_state['ai_insights'].append({
                                'filename': filename,
                                'insights': ai_insights,
                                'timestamp': datetime.now().isoformat()
                            })
                        else:
                            # Fallback to regex-only extraction
                            row, fields_extracted, processing_time = extract_data_smart_regex(content)
                            confidence_scores = [0.5] * len(row)  # Default confidence
                            ai_insights = {}
                        
                        # Update session state
                        st.session_state['report_data'].append(row)
                        st.session_state['extraction_stats']['total_extractions'] += 1
                        st.session_state['extraction_stats']['fields_extracted'] += fields_extracted
                        st.session_state['extraction_stats']['processing_times'].append(processing_time)
                        
                        if fields_extracted > 0:
                            st.session_state['extraction_stats']['successful_extractions'] += 1
                    
                    progress_bar.progress((idx + 1) / len(files_to_process))
                
                # Show results
                total_files = len(files_to_process)
                total_fields = sum([len([f for f in row if f]) for row in st.session_state['report_data'][-total_files:]])
                avg_processing_time = sum(st.session_state['extraction_stats']['processing_times'][-total_files:]) / total_files
                
                success_class = "ai-success-message" if enable_ai_enhancement else "success-message"
                enhancement_text = " with AI Enhancement" if enable_ai_enhancement and ADVANCED_AI_AVAILABLE else ""
                
                st.markdown(f"""
                <div class="{success_class}">
                    ✅ {total_files} report(s) processed successfully{enhancement_text}!<br>
                    📊 Extracted {total_fields} total fields in {avg_processing_time:.2f} avg seconds per report
                </div>
                """, unsafe_allow_html=True)
                st.rerun()
        
        with col2:
            if st.button("🧹 Clear Input", use_container_width=True):
                st.rerun()
        
        with col3:
            if st.session_state['report_data']:
                # Prepare data for Excel export
                confidence_data = []
                if st.session_state['extraction_stats']['confidence_scores'] and enable_ai_enhancement:
                    # Reshape confidence scores for export
                    num_reports = len(st.session_state['report_data'])
                    scores_per_report = len(HP_TEMPLATE_FIELDS)
                    for i in range(num_reports):
                        start_idx = i * scores_per_report
                        end_idx = start_idx + scores_per_report
                        if end_idx <= len(st.session_state['extraction_stats']['confidence_scores']):
                            confidence_data.append(st.session_state['extraction_stats']['confidence_scores'][start_idx:end_idx])
                        else:
                            confidence_data.append([0.5] * scores_per_report)
                
                excel_data = create_excel_report(st.session_state['report_data'], confidence_data)
                if excel_data.getvalue():
                    st.download_button(
                        "📊 Download Excel",
                        data=excel_data,
                        file_name=f"hp_police_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True
                    )
        
        with col4:
            if st.session_state['ai_insights'] and show_ai_insights:
                st.download_button(
                    "🤖 AI Insights",
                    data=json.dumps(st.session_state['ai_insights'], indent=2),
                    file_name=f"ai_insights_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    use_container_width=True
                )
    
    # Results display
    if st.session_state['report_data']:
        st.markdown('<div class="section-card ai-section-card">', unsafe_allow_html=True)
        st.markdown("### 📊 Extracted Data with AI Analysis")
        
        # Display latest extraction
        latest_row = st.session_state['report_data'][-1]
        
        # Get confidence scores for latest extraction
        latest_confidence = []
        if (st.session_state['extraction_stats']['confidence_scores'] and 
            len(st.session_state['extraction_stats']['confidence_scores']) >= len(HP_TEMPLATE_FIELDS)):
            latest_confidence = st.session_state['extraction_stats']['confidence_scores'][-len(HP_TEMPLATE_FIELDS):]
        else:
            latest_confidence = [0.5] * len(HP_TEMPLATE_FIELDS)
        
        for i, (field_name, value, confidence) in enumerate(zip(HP_TEMPLATE_FIELDS, latest_row, latest_confidence)):
            field_class = "ai-enhanced-field" if confidence > confidence_threshold else "field-card"
            confidence_class = get_confidence_class(confidence)
            confidence_text = get_confidence_text(confidence)
            
            st.markdown(f"""
            <div class="{field_class}">
                <div class="field-label">
                    {i+1}. {field_name}:
                    <span class="confidence-indicator {confidence_class}">{confidence_text}</span>
                </div>
                <div class="field-value">{value if value else 'No data extracted'}</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # AI Insights Panel
        if show_ai_insights and st.session_state['ai_insights']:
            latest_insights = st.session_state['ai_insights'][-1]['insights']
            
            with st.expander("🤖 AI Analysis & Insights", expanded=True):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**📈 Report Validation**")
                    if 'validation' in latest_insights:
                        validation = latest_insights['validation']
                        st.progress(validation['score'])
                        st.markdown(f"Structure Score: {validation['score']:.1%}")
                        
                        with st.expander("Validation Details"):
                            for detail in validation['details']:
                                st.markdown(detail)
                
                with col2:
                    st.markdown("**🎯 AI Suggestions**")
                    if 'suggestions' in latest_insights:
                        for suggestion in latest_insights['suggestions']:
                            st.markdown(f"• {suggestion}")
                
                if 'entities' in latest_insights and latest_insights['entities']:
                    st.markdown("**🏷️ Detected Entities**")
                    entities_df = pd.DataFrame(latest_insights['entities'])
                    if not entities_df.empty:
                        st.dataframe(entities_df[['word', 'entity_group', 'score']], use_container_width=True)
        
        # Data table for multiple reports
        if len(st.session_state['report_data']) > 1:
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.markdown("### 🗂️ All Reports Summary")
            
            df = pd.DataFrame(st.session_state['report_data'], columns=HP_TEMPLATE_FIELDS)
            
            # Add confidence indicators to column names
            if enable_ai_enhancement and st.session_state['extraction_stats']['confidence_scores']:
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.dataframe(df, use_container_width=True, hide_index=True)
                with col2:
                    st.markdown("**📊 Overall Quality**")
                    avg_confidence = sum(st.session_state['extraction_stats']['confidence_scores']) / len(st.session_state['extraction_stats']['confidence_scores'])
                    st.metric("Avg Confidence", f"{avg_confidence:.1%}")
                    
                    high_conf_fields = sum(1 for c in st.session_state['extraction_stats']['confidence_scores'] if c >= 0.7)
                    total_fields = len(st.session_state['extraction_stats']['confidence_scores'])
                    st.metric("High Confidence Fields", f"{high_conf_fields}/{total_fields}")
            else:
                st.dataframe(df, use_container_width=True, hide_index=True)
            
            st.markdown('</div>', unsafe_allow_html=True)

def extract_data_smart_regex(text: str) -> Tuple[List[str], int, float]:
    """Fallback regex extraction for when AI is not available"""
    start_time = time.time()
    row = [""] * len(HP_TEMPLATE_FIELDS)
    fields_extracted = 0
    
    # Clean text
    clean_text = re.sub(r'\s+', ' ', text.strip())
    clean_text = re.sub(r'[^\w\s\-.:,/()&@]', ' ', clean_text)
    
    for field_index, patterns in FIELD_PATTERNS.items():
        best_match = ""
        
        for pattern in patterns:
            try:
                matches = re.finditer(pattern, clean_text, re.IGNORECASE | re.MULTILINE)
                for match in matches:
                    matched_text = match.group(1) if match.groups() else match.group(0)
                    matched_text = matched_text.strip()
                    
                    # Quality check
                    if len(matched_text) > len(best_match) and len(matched_text) > 2:
                        best_match = matched_text
            except Exception:
                continue
        
        if best_match:
            row[field_index] = best_match
            fields_extracted += 1
    
    # Post-processing improvements
    row = apply_smart_improvements(row)
    
    processing_time = time.time() - start_time
    return row, fields_extracted, processing_time

def apply_smart_improvements(row: List[str]) -> List[str]:
    """Apply smart improvements to extracted data"""
    try:
        # Standardize date format (field 5)
        if row[5]:
            date_match = re.search(r'(\d{1,2})[.\-/](\d{1,2})[.\-/](\d{2,4})', row[5])
            if date_match:
                day, month, year = date_match.groups()
                if len(year) == 2:
                    year = '20' + year
                row[5] = f"{day.zfill(2)}.{month.zfill(2)}.{year}"
        
        # Standardize "Nil" responses
        for i in [6, 7, 8, 11]:
            if row[i] and row[i].lower().strip() in ['nil', 'none', 'no', 'na']:
                row[i] = 'Nil'
        
        # Clean up districts list (field 2)
        if row[2]:
            districts = re.split(r'[,;]\s*', row[2])
            districts = [d.strip().title() for d in districts if d.strip()]
            if len(districts) > 1:
                row[2] = ', '.join(districts)
        
    except Exception:
        pass
    
    return row

# Footer with AI attribution
footer_text = "🚔 HP Police ReportStream Pro AI • Himachal Pradesh Police • 2024<br>"
if ADVANCED_AI_AVAILABLE:
    footer_text += "Powered by Transformers, Sentence-BERT & Advanced NLP • Built with Streamlit"
else:
    footer_text += "Standard Mode • Built with Streamlit • Install AI packages for enhanced features"

st.markdown(f"""
    <div class="footer">
        {footer_text}
    </div>
""", unsafe_allow_html=True)

if __name__ == "__main__":
    main()
