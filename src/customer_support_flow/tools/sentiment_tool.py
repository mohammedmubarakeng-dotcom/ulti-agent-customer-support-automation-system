"""
Sentiment Analysis Tool using VADER
Provides rule-based sentiment scoring without requiring an LLM call.
"""
from crewai.tools import BaseTool
from pydantic import BaseModel, Field
from typing import Type
import json

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False


class SentimentInput(BaseModel):
    text: str = Field(description="The customer ticket text to analyze for sentiment")


class SentimentAnalysisTool(BaseTool):
    name: str = "Sentiment Analysis Tool"
    description: str = (
        "Analyzes the sentiment of customer text using VADER. "
        "Returns sentiment label (POSITIVE/NEUTRAL/NEGATIVE) and a compound score from -1.0 to 1.0. "
        "Also identifies urgency signals like 'urgent', 'immediately', 'broken', 'can't access', etc."
    )
    args_schema: Type[BaseModel] = SentimentInput

    def _run(self, text: str) -> str:
        result = self._analyze(text)
        return json.dumps(result, indent=2)

    def _analyze(self, text: str) -> dict:
        # VADER Sentiment
        if VADER_AVAILABLE:
            analyzer = SentimentIntensityAnalyzer()
            scores = analyzer.polarity_scores(text)
            compound = scores["compound"]
        else:
            # Fallback: simple keyword scoring
            compound = self._simple_sentiment(text)

        # Label assignment
        if compound >= 0.05:
            sentiment = "POSITIVE"
        elif compound <= -0.05:
            sentiment = "NEGATIVE"
        else:
            sentiment = "NEUTRAL"

        # Urgency keyword detection
        urgency_high = [
            "urgent", "immediately", "asap", "broken", "down", "can't access",
            "cannot access", "data loss", "lost data", "hacked", "unauthorized",
            "charge", "fraud", "refund", "double charged", "overcharged",
            "won't load", "not working", "critical", "emergency", "severe"
        ]
        urgency_medium = [
            "problem", "issue", "error", "slow", "delay", "waiting",
            "not received", "missing", "incorrect", "wrong", "concerned",
            "disappointed", "frustrated", "help", "please fix"
        ]

        text_lower = text.lower()
        urgency_signal = "LOW"
        matched_keywords = []

        for kw in urgency_high:
            if kw in text_lower:
                urgency_signal = "HIGH"
                matched_keywords.append(kw)

        if urgency_signal != "HIGH":
            for kw in urgency_medium:
                if kw in text_lower:
                    urgency_signal = "MEDIUM"
                    matched_keywords.append(kw)

        requires_hitl = (sentiment == "NEGATIVE" or urgency_signal == "HIGH")

        return {
            "sentiment": sentiment,
            "sentiment_score": round(compound, 4),
            "urgency_signal": urgency_signal,
            "matched_keywords": matched_keywords,
            "requires_hitl": requires_hitl,
            "raw_scores": {
                "positive": round(scores.get("pos", 0), 4) if VADER_AVAILABLE else 0,
                "negative": round(scores.get("neg", 0), 4) if VADER_AVAILABLE else 0,
                "neutral": round(scores.get("neu", 0), 4) if VADER_AVAILABLE else 0,
            }
        }

    def _simple_sentiment(self, text: str) -> float:
        """Fallback sentiment when VADER not available."""
        positive_words = ["thank", "great", "good", "love", "excellent", "happy", "pleased"]
        negative_words = ["terrible", "awful", "bad", "hate", "worst", "broken", "frustrated", "angry"]
        text_lower = text.lower()
        pos = sum(1 for w in positive_words if w in text_lower)
        neg = sum(1 for w in negative_words if w in text_lower)
        if pos + neg == 0:
            return 0.0
        return (pos - neg) / (pos + neg)
