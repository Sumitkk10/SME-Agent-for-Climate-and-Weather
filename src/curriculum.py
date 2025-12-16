"""
Curriculum planning and export utilities for SME core capabilities (Step D).

Generates structured lesson plans from topic lists and can export to PDF, DOCX,
or PPTX for easy sharing with educators.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Any
from pathlib import Path

from fpdf import FPDF
from docx import Document
from pptx import Presentation
from pptx.util import Pt

logger = logging.getLogger(__name__)


@dataclass
class LessonPlan:
    topic: str
    essential_question: str
    objectives: List[str]
    key_points: List[str]
    activities: List[str]
    assessment: str
    duration_minutes: int
    resources: List[str]


@dataclass
class CurriculumPlan:
    grade_band: str
    weeks: int
    skills_focus: List[str]
    enrichment: List[str]
    lessons: List[LessonPlan] = field(default_factory=list)
    raw_content: Optional[Dict[str, Any]] = None


class CurriculumPlanner:
    """Create structured curriculum plans from topic lists."""

    GRADE_BAND_DETAILS: Dict[str, Dict[str, str]] = {
        "K1-5": {"label": "Primary School", "tone": "simple", "duration": 35},
        "K6-8": {"label": "Middle School", "tone": "guided", "duration": 45},
        "K9-10": {"label": "Early High School", "tone": "inquisitive", "duration": 55},
        "K11-12": {"label": "Upper High School", "tone": "analytical", "duration": 60},
    }

    DEFAULT_SKILLS = [
        "Scientific inquiry",
        "Data literacy",
        "Systems thinking",
        "Climate resilience",
    ]

    ENRICHMENT_IDEAS = [
        "Design a science night showcase",
        "Interview a local meteorologist",
        "Collect and plot weather data over two weeks",
        "Prototype a community climate action idea",
    ]

    def build_plan(
        self,
        topics: List[str],
        grade_band: str,
        weeks: Optional[int] = None,
        custom_objectives: Optional[List[str]] = None,
    ) -> CurriculumPlan:
        if not topics:
            raise ValueError("At least one topic is required to build a curriculum.")

        grade_band = grade_band.upper()
        grade_details = self.GRADE_BAND_DETAILS.get(grade_band, self.GRADE_BAND_DETAILS["K6-8"])
        weeks = weeks or max(len(topics), 1)

        lessons: List[LessonPlan] = []
        for index, topic in enumerate(topics, 1):
            duration = grade_details["duration"]
            essential_question = self._build_essential_question(topic, grade_details["tone"])
            objectives = custom_objectives or self._build_objectives(topic, grade_details["tone"])
            key_points = self._build_key_points(topic)
            activities = self._build_activities(topic, grade_band, index)
            assessment = self._build_assessment(topic, grade_details["tone"])
            resources = self._build_resources(topic)

            lessons.append(
                LessonPlan(
                    topic=topic,
                    essential_question=essential_question,
                    objectives=objectives,
                    key_points=key_points,
                    activities=activities,
                    assessment=assessment,
                    duration_minutes=duration,
                    resources=resources,
                )
            )

        return CurriculumPlan(
            grade_band=grade_band,
            weeks=weeks,
            skills_focus=self.DEFAULT_SKILLS,
            enrichment=self.ENRICHMENT_IDEAS[:2],
            lessons=lessons,
        )

    def _build_essential_question(self, topic: str, tone: str) -> str:
        tone_map = {
            "simple": "What should we know about",
            "guided": "How does",
            "inquisitive": "Why is",
            "analytical": "In what ways does",
        }
        start = tone_map.get(tone, "How does")
        return f"{start} {topic.lower()} impact our community?"

    def _build_objectives(self, topic: str, tone: str) -> List[str]:
        base = topic.title()
        return [
            f"Describe the key idea behind {base}.",
            f"Explain how {topic.lower()} connects to daily weather or climate.",
            f"Create a visual or model that shows {topic.lower()} in action.",
        ] if tone in {"simple", "guided"} else [
            f"Analyze the drivers that influence {topic.lower()}.",
            f"Evaluate impacts of {topic.lower()} using evidence.",
            f"Design a classroom investigation that illustrates {topic.lower()}.",
        ]

    def _build_key_points(self, topic: str) -> List[str]:
        return [
            f"Definition and real-world context of {topic.lower()}",
            f"Key variables or factors that influence {topic.lower()}",
            f"Why understanding {topic.lower()} matters for climate literacy",
        ]

    def _build_activities(self, topic: str, grade_band: str, lesson_number: int) -> List[str]:
        templates = {
            "K1-5": [
                f"Hands-on demonstration: build a simple model showing {topic.lower()}",
                f"Storytelling circle: share examples of {topic.lower()} in our town",
            ],
            "K6-8": [
                f"Lab notebook prompt #{lesson_number}: record observations related to {topic.lower()}",
                f"Collaborative concept map connecting {topic.lower()} to previous lessons",
            ],
            "K9-10": [
                f"Data dive: interpret a graph about {topic.lower()} trends",
                f"Socratic seminar on causes and effects of {topic.lower()}",
            ],
            "K11-12": [
                f"Case study comparison: local vs. global examples of {topic.lower()}",
                f"Research sprint citing at least two sources about {topic.lower()}",
            ],
        }
        return templates.get(grade_band, templates["K6-8"])

    def _build_assessment(self, topic: str, tone: str) -> str:
        if tone in {"simple", "guided"}:
            return f"Exit ticket: Draw or write one fact about {topic.lower()}."
        return f"Performance task: Present evidence-based findings about {topic.lower()}."

    def _build_resources(self, topic: str) -> List[str]:
        return [
            f"RAG knowledge base excerpts on {topic.lower()}",
            "NOAA Climate.gov classroom resources",
            "Local weather station data set",
        ]


class LLMCurriculumGenerator:
    """
    Use an LLM to draft curriculum plans with richer, contextual content.
    Falls back to the deterministic planner if parsing fails.
    """

    SYSTEM_PROMPT = (
        "You are an expert K-12 climate & weather curriculum designer. "
        "Return only strict JSON that matches the requested schema."
    )

    def __init__(self, llm, fallback_planner: Optional[CurriculumPlanner] = None):
        self.llm = llm
        self.fallback_planner = fallback_planner or CurriculumPlanner()

    def generate_from_topics(
        self,
        topics: List[str],
        grade_band: str,
        weeks: Optional[int] = None,
    ) -> CurriculumPlan:
        if not topics:
            raise ValueError("Topics list cannot be empty for curriculum generation.")

        grade_band = grade_band.upper()
        weeks = weeks or max(len(topics), 1)

        prompt = self._build_topics_prompt(topics, grade_band, weeks)
        return self._generate_plan(prompt, grade_band, weeks, fallback_topics=topics)

    def generate_from_request(
        self,
        request_text: str,
        default_grade_band: str = "K6-8",
    ) -> CurriculumPlan:
        prompt = self._build_request_prompt(request_text, default_grade_band)
        return self._generate_plan(prompt, default_grade_band, None, fallback_topics=None)

    def _generate_plan(
        self,
        prompt: str,
        default_grade_band: str,
        default_weeks: Optional[int],
        fallback_topics: Optional[List[str]],
    ) -> CurriculumPlan:
        if not self.llm:
            logger.warning("LLM unavailable; reverting to rule-based planner.")
            return self._fallback_plan(default_grade_band, default_weeks, fallback_topics)

        try:
            logger.info("Sending prompt to LLM...")
            response = self.llm.generate(
                prompt=prompt,
                system_prompt=self.SYSTEM_PROMPT,
                temperature=0.4,
                max_tokens=15000,
            )
            raw_content = getattr(response, "content", response)
            logger.info(f"LLM raw content received: {raw_content}")
            plan_dict = self._parse_response(raw_content)
            logger.info("Successfully parsed JSON response.")
            
            try:
                return self._dict_to_plan(plan_dict, default_grade_band, default_weeks, fallback_topics)
            except Exception as map_exc:
                logger.warning(f"Mapping to strict schema failed: {map_exc}. Using raw content.")
                return CurriculumPlan(
                    grade_band=default_grade_band,
                    weeks=default_weeks or 1,
                    skills_focus=[],
                    enrichment=[],
                    lessons=[],
                    raw_content=plan_dict
                )

        except Exception as exc:
            logger.error(f"LLM generation error: {exc}", exc_info=True)
            logger.warning(f"LLM curriculum generation failed: {exc}")
            return self._fallback_plan(default_grade_band, default_weeks, fallback_topics)

    def _fallback_plan(
        self,
        grade_band: str,
        weeks: Optional[int],
        topics: Optional[List[str]],
    ) -> CurriculumPlan:
        if topics:
            return self.fallback_planner.build_plan(topics, grade_band, weeks=weeks)
        # If user request didn't specify topics, seed with broad essentials
        default_topics = ["Weather Basics", "Water Cycle", "Climate Change"]
        return self.fallback_planner.build_plan(default_topics, grade_band, weeks=weeks)

    def _parse_response(self, content: str) -> Dict[str, Any]:
        cleaned = content.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:].lstrip()

        data = None
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end != -1 and end > start:
                snippet = cleaned[start : end + 1]
                try:
                    data = json.loads(snippet)
                except json.JSONDecodeError as exc:
                    logger.warning(f"JSON parse failed for curriculum snippet: {exc}")
                    logger.debug("LLM curriculum payload snippet: %s", snippet[:5000])
                    raise
            else:
                raise

        # Handle common LLM nesting (e.g. {"curriculum_plan": {...}})
        if isinstance(data, dict):
            if "lessons" in data:
                return data
            
            # Look for a nested object that has 'lessons'
            for key, value in data.items():
                if isinstance(value, dict) and "lessons" in value:
                    logger.info(f"Unwrapping JSON from root key '{key}'")
                    return value

        return data

    def _dict_to_plan(
        self,
        payload: Dict[str, Any],
        default_grade_band: str,
        default_weeks: Optional[int],
        fallback_topics: Optional[List[str]],
    ) -> CurriculumPlan:
        grade_band = (payload.get("grade_band") or default_grade_band).upper()
        weeks = int(payload.get("weeks") or default_weeks or len(payload.get("lessons", [])) or 1)
        skills = payload.get("skills_focus") or CurriculumPlanner.DEFAULT_SKILLS
        enrichment = payload.get("enrichment") or CurriculumPlanner.ENRICHMENT_IDEAS[:2]
        lessons_data = payload.get("lessons") or []

        if not lessons_data and fallback_topics:
            return self.fallback_planner.build_plan(fallback_topics, grade_band, weeks=weeks)

        if not lessons_data:
            raise ValueError("LLM returned no lessons.")

        lessons: List[LessonPlan] = []
        for idx, lesson in enumerate(lessons_data, 1):
            lessons.append(self._normalize_lesson(lesson, grade_band, idx))

        if not lessons:
            topics = fallback_topics or ["Climate Science Foundations"]
            return self.fallback_planner.build_plan(topics, grade_band, weeks=weeks)

        return CurriculumPlan(
            grade_band=grade_band,
            weeks=weeks,
            skills_focus=skills,
            enrichment=enrichment,
            lessons=lessons,
        )

    def _normalize_lesson(self, lesson: Dict[str, Any], grade_band: str, idx: int) -> LessonPlan:
        # Robust key lookup to handle LLM variations
        topic_val = lesson.get("topic") or lesson.get("title") or lesson.get("lesson_title")
        topic = self._require_text(topic_val, f"lesson[{idx}].topic (keys: {list(lesson.keys())})")

        eq_val = lesson.get("essential_question") or lesson.get("question") or lesson.get("big_idea")
        essential_question = self._require_text(
            eq_val,
            f"lesson[{idx}].essential_question",
        )

        # Relaxed constraints to prevent fallbacks on minor missing items
        objectives = self._require_list(lesson.get("objectives"), 1, f"lesson[{idx}].objectives")
        key_points = self._require_list(lesson.get("key_points"), 1, f"lesson[{idx}].key_points")
        activities = self._require_list(lesson.get("activities"), 1, f"lesson[{idx}].activities")
        
        assess_val = lesson.get("assessment") or lesson.get("assessments") or lesson.get("evaluation")
        if isinstance(assess_val, list):
             # Join them into a string or pick the first one
             assess_val = "; ".join([str(a.get("description", a)) if isinstance(a, dict) else str(a) for a in assess_val])

        assessment = self._require_text(assess_val, f"lesson[{idx}].assessment")
        
        # Resources are optional-ish, so min_items=0 or 1 is safer
        resources = self._require_list(lesson.get("resources"), 0, f"lesson[{idx}].resources")

        duration = lesson.get("duration_minutes") or lesson.get("duration")
        try:
            if isinstance(duration, str):
                # Extract first number found in string like "50 minutes"
                import re
                digits = re.findall(r'\d+', duration)
                duration_minutes = int(digits[0]) if digits else 45
            elif isinstance(duration, (int, float)):
                duration_minutes = int(duration)
            else:
                raise ValueError("Invalid duration type")
        except (TypeError, ValueError):
            # Default based on grade band if parsing fails
            defaults = {"K1-5": 35, "K6-8": 45, "K9-10": 55, "K11-12": 60}
            duration_minutes = defaults.get(grade_band, 45)

        return LessonPlan(
            topic=topic,
            essential_question=essential_question,
            objectives=objectives,
            key_points=key_points,
            activities=activities,
            assessment=assessment,
            duration_minutes=duration_minutes,
            resources=resources,
        )

    @staticmethod
    def _require_text(value: Optional[Any], field_name: str) -> str:
        if not isinstance(value, str):
            raise ValueError(f"Missing or invalid {field_name}")
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(f"{field_name} cannot be empty")
        return cleaned

    @staticmethod
    def _require_list(value: Optional[Any], min_items: int, field_name: str) -> List[str]:
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            raise ValueError(f"{field_name} must be a list with at least {min_items} entries")
        cleaned = [str(item).strip() for item in value if str(item).strip()]
        if len(cleaned) < min_items:
            raise ValueError(f"{field_name} must contain at least {min_items} non-empty items")
        return cleaned

    def _build_topics_prompt(self, topics: List[str], grade_band: str, weeks: int) -> str:
        topic_block = "\n".join(f"- {topic}" for topic in topics)
        return (
            f"Design a {weeks}-week climate & weather curriculum for grade band {grade_band}.\n"
            f"Topics to cover:\n{topic_block}\n\n"
            "Author detailed lessons that feel like an experienced educator wrote them.\n"
            "- Use specific, engaging lesson titles (no 'Untitled Lesson').\n"
            "- Essential question: 1 sentence connecting science to real-world stakes.\n"
            "- Objectives: 3 measurable, student-facing bullets using grade-appropriate verbs.\n"
            "- Key points: 3 factual statements anchoring core science ideas.\n"
            "- Activities: 2+ hands-on / inquiry tasks tied to climate/weather literacy (labs, data dives, mapping, debates, etc.).\n"
            "- Assessment: 1 concrete check (exit ticket, rubric, presentation, project) describing evidence of learning.\n"
            "- Resources: 2+ credible sources (e.g., NOAA, NASA, local data sets, lab materials) with short descriptions.\n"
            "- duration_minutes: integer between 35 and 75.\n"
            "- Do NOT leave any field blank or use placeholders like 'TBD'.\n\n"
            "Return ONLY valid JSON in this schema (fill in every field):\n"
            "{\n"
            f'  "grade_band": "{grade_band}",\n'
            f'  "curriculum_title": "{topic_block}",\n'
            f'  "weeks": {weeks},\n'
            '  "skills_focus": ["skill one", "skill two", "..."],\n'
            '  "enrichment": ["extension idea 1", "extension idea 2"],\n'
            '  "lessons": [\n'
            "    {\n"
            '      "topic": "Specific lesson title",\n'
            '      "essential_question": "Question",\n'
            '      "objectives": ["objective 1", "objective 2", "objective 3"],\n'
            '      "key_points": ["point 1", "point 2", "point 3"],\n'
            '      "activities": ["activity 1", "activity 2"],\n'
            '      "assessment": "assessment description",\n'
            '      "duration_minutes": 50,\n'
            '      "resources": ["resource 1", "resource 2"]\n'
            "    }\n"
            "  ]\n"
            "}\n"
            "Output nothing besides this JSON."
        )

    def _build_request_prompt(self, request_text: str, default_grade_band: str) -> str:
        return (
            "Create a climate & weather curriculum plan from the educator request below.\n"
            f"Default grade band if unspecified: {default_grade_band}.\n"
            "Produce 3-6 cohesive lessons. Follow the same strict requirements for titles, essential questions, objectives, key points, activities, assessments, and resources—no blanks or placeholders.\n"
            "Return ONLY JSON in the schema described previously.\n"
            f"Educator request:\n\"\"\"{request_text}\"\"\""
        )


class CurriculumExporter:
    """Export curriculum plans to educator-friendly formats."""

    SUPPORTED_FORMATS = {"pdf", "docx", "pptx"}

    @classmethod
    def export(cls, plan: CurriculumPlan, export_format: str, output_path: str) -> str:
        fmt = export_format.lower()
        if fmt not in cls.SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported export format '{export_format}'. Choose from {cls.SUPPORTED_FORMATS}.")

        destination = cls._normalize_output_path(output_path, fmt)

        try:
            if fmt == "pdf":
                cls._export_pdf(plan, destination)
            elif fmt == "docx":
                cls._export_docx(plan, destination)
            elif fmt == "pptx":
                cls._export_pptx(plan, destination)
        except Exception as e:
            logger.warning(f"Export to {fmt} failed: {e}. Falling back to JSON dump.")
            # Fallback: save as JSON
            json_dest = cls._normalize_output_path(output_path, "json")
            with open(json_dest, "w", encoding="utf-8") as f:
                data = plan.raw_content if plan.raw_content else asdict(plan)
                json.dump(data, f, indent=2)
            return json_dest

        return destination

    @staticmethod
    def _normalize_output_path(path: str, extension: str) -> str:
        output = Path(path)
        if output.suffix.lower() != f".{extension}":
            output = output.with_suffix(f".{extension}")
        output.parent.mkdir(parents=True, exist_ok=True)
        return str(output)

    @staticmethod
    def _export_pdf(plan: CurriculumPlan, destination: str) -> None:
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, f"Curriculum Plan ({plan.grade_band})", ln=True)
        pdf.set_font("Helvetica", "", 12)
        
        if not plan.lessons and plan.raw_content:
            CurriculumExporter._render_flexible_pdf(pdf, plan.raw_content)
            pdf.output(destination)
            return

        pdf.cell(0, 8, f"Weeks: {plan.weeks}", ln=True)
        pdf.multi_cell(0, 8, "Skills Focus: " + ", ".join(plan.skills_focus))
        pdf.ln(4)

        for idx, lesson in enumerate(plan.lessons, 1):
            pdf.set_font("Helvetica", "B", 14)
            pdf.cell(0, 8, f"Lesson {idx}: {lesson.topic}", ln=True)
            pdf.set_font("Helvetica", "I", 11)
            pdf.multi_cell(0, 6, f"Essential Question: {lesson.essential_question}")
            pdf.set_font("Helvetica", "", 11)
            pdf.multi_cell(0, 6, "Objectives: " + "; ".join(lesson.objectives))
            pdf.multi_cell(0, 6, "Activities: " + "; ".join(lesson.activities))
            pdf.multi_cell(0, 6, f"Assessment: {lesson.assessment}")
            pdf.multi_cell(0, 6, "Resources: " + ", ".join(lesson.resources))
            pdf.ln(4)

        pdf.output(destination)

    @staticmethod
    def _render_flexible_pdf(pdf: FPDF, data: Any) -> None:
        # Attempt to identify structure
        lessons = []
        metadata = {}

        if isinstance(data, list):
            lessons = data
        elif isinstance(data, dict):
            # Extract metadata and look for a list of lessons
            for k, v in data.items():
                if isinstance(v, list) and v and isinstance(v[0], dict):
                    lessons = v
                elif isinstance(v, (str, int, float, bool)):
                    metadata[k] = v
                elif isinstance(v, list) and all(isinstance(x, str) for x in v):
                    metadata[k] = ", ".join(v)

        # Render Metadata
        pdf.set_font("Helvetica", "", 12)
        for k, v in metadata.items():
            key_str = str(k).replace("_", " ").title()
            pdf.set_font("Helvetica", "B", 12)
            pdf.cell(50, 6, f"{key_str}: ", ln=0)
            pdf.set_font("Helvetica", "", 12)
            pdf.multi_cell(0, 6, str(v))
        
        if metadata:
            pdf.ln(5)

        # Render Lessons
        if lessons:
            for i, lesson in enumerate(lessons, 1):
                if not isinstance(lesson, dict): continue
                
                # Title
                title_keys = ["topic", "title", "name", "lesson_title", "lesson_name"]
                title = f"Lesson {i}"
                for tk in title_keys:
                    if tk in lesson:
                        title = f"Lesson {i}: {lesson[tk]}"
                        break
                
                pdf.set_font("Helvetica", "B", 14)
                pdf.cell(0, 8, title, ln=True)
                
                # Content
                for k, v in lesson.items():
                    if k in title_keys: continue
                    
                    key_str = str(k).replace("_", " ").title()
                    pdf.set_font("Helvetica", "I", 11)
                    pdf.cell(0, 6, f"{key_str}:", ln=True)
                    
                    pdf.set_font("Helvetica", "", 11)
                    if isinstance(v, list):
                        for item in v:
                            # Handle list of strings or dicts
                            if isinstance(item, dict):
                                item_str = ", ".join(f"{ik}: {iv}" for ik, iv in item.items())
                                pdf.multi_cell(0, 6, f"- {item_str}")
                            else:
                                pdf.multi_cell(0, 6, f"- {item}")
                    else:
                        pdf.multi_cell(0, 6, str(v))
                pdf.ln(4)
        else:
            # Fallback if no structure found
            pdf.set_font("Courier", "", 10)
            pdf.multi_cell(0, 5, json.dumps(data, indent=2))

    @staticmethod
    def _export_docx(plan: CurriculumPlan, destination: str) -> None:
        doc = Document()
        doc.add_heading(f"Curriculum Plan ({plan.grade_band})", level=0)
        
        if not plan.lessons and plan.raw_content:
            CurriculumExporter._render_flexible_docx(doc, plan.raw_content)
            doc.save(destination)
            return

        doc.add_paragraph(f"Weeks: {plan.weeks}")
        doc.add_paragraph("Skills Focus: " + ", ".join(plan.skills_focus))

        for idx, lesson in enumerate(plan.lessons, 1):
            doc.add_heading(f"Lesson {idx}: {lesson.topic}", level=1)
            doc.add_paragraph(f"Essential Question: {lesson.essential_question}")

            doc.add_heading("Objectives", level=2)
            for obj in lesson.objectives:
                doc.add_paragraph(obj, style="List Bullet")

            doc.add_heading("Activities", level=2)
            for activity in lesson.activities:
                doc.add_paragraph(activity, style="List Bullet")

            doc.add_heading("Assessment", level=2)
            doc.add_paragraph(lesson.assessment)

            doc.add_heading("Resources", level=2)
            for resource in lesson.resources:
                doc.add_paragraph(resource, style="List Bullet")

        doc.add_heading("Enrichment Ideas", level=1)
        for idea in plan.enrichment:
            doc.add_paragraph(idea, style="List Bullet")

        doc.save(destination)

    @staticmethod
    def _render_flexible_docx(doc: Document, data: Any) -> None:
        lessons = []
        metadata = {}

        if isinstance(data, list):
            lessons = data
        elif isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, list) and v and isinstance(v[0], dict):
                    lessons = v
                elif isinstance(v, (str, int, float, bool)):
                    metadata[k] = v
                elif isinstance(v, list) and all(isinstance(x, str) for x in v):
                    metadata[k] = ", ".join(v)

        # Metadata
        for k, v in metadata.items():
            p = doc.add_paragraph()
            run = p.add_run(f"{str(k).replace('_', ' ').title()}: ")
            run.bold = True
            p.add_run(str(v))

        # Lessons
        if lessons:
            for i, lesson in enumerate(lessons, 1):
                if not isinstance(lesson, dict): continue
                
                title_keys = ["topic", "title", "name", "lesson_title", "lesson_name"]
                title = f"Lesson {i}"
                for tk in title_keys:
                    if tk in lesson:
                        title = f"Lesson {i}: {lesson[tk]}"
                        break
                
                doc.add_heading(title, level=1)
                
                for k, v in lesson.items():
                    if k in title_keys: continue
                    
                    doc.add_heading(str(k).replace("_", " ").title(), level=2)
                    
                    if isinstance(v, list):
                        for item in v:
                            if isinstance(item, dict):
                                item_str = ", ".join(f"{ik}: {iv}" for ik, iv in item.items())
                                doc.add_paragraph(item_str, style="List Bullet")
                            else:
                                doc.add_paragraph(str(item), style="List Bullet")
                    else:
                        doc.add_paragraph(str(v))
        else:
            doc.add_paragraph(json.dumps(data, indent=2))

    @staticmethod
    def _export_pptx(plan: CurriculumPlan, destination: str) -> None:
        prs = Presentation()
        title_slide_layout = prs.slide_layouts[0]
        slide = prs.slides.add_slide(title_slide_layout)
        slide.shapes.title.text = f"Curriculum Plan ({plan.grade_band})"
        
        if not plan.lessons and plan.raw_content:
            CurriculumExporter._render_flexible_pptx(prs, plan.raw_content)
            prs.save(destination)
            return

        slide.placeholders[1].text = f"Weeks: {plan.weeks}\nSkills: {', '.join(plan.skills_focus)}"

        bullet_layout = prs.slide_layouts[1]
        for lesson in plan.lessons:
            slide = prs.slides.add_slide(bullet_layout)
            slide.shapes.title.text = lesson.topic
            body = slide.shapes.placeholders[1].text_frame
            body.clear()
            essential = body.add_paragraph()
            essential.text = f"Essential Question: {lesson.essential_question}"
            essential.font.size = Pt(14)

            obj_title = body.add_paragraph()
            obj_title.text = "Objectives:"
            obj_title.font.bold = True
            for objective in lesson.objectives:
                para = body.add_paragraph()
                para.text = f"- {objective}"
                para.level = 1

            activity_title = body.add_paragraph()
            activity_title.text = "Activities:"
            activity_title.font.bold = True
            for activity in lesson.activities:
                para = body.add_paragraph()
                para.text = f"- {activity}"
                para.level = 1

        prs.save(destination)

    @staticmethod
    def _render_flexible_pptx(prs: Presentation, data: Any) -> None:
        lessons = []
        metadata = {}

        if isinstance(data, list):
            lessons = data
        elif isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, list) and v and isinstance(v[0], dict):
                    lessons = v
                elif isinstance(v, (str, int, float, bool)):
                    metadata[k] = v
                elif isinstance(v, list) and all(isinstance(x, str) for x in v):
                    metadata[k] = ", ".join(v)

        # Metadata slide
        if metadata:
            bullet_layout = prs.slide_layouts[1]
            slide = prs.slides.add_slide(bullet_layout)
            slide.shapes.title.text = "Overview"
            body = slide.shapes.placeholders[1].text_frame
            body.clear()
            for k, v in metadata.items():
                p = body.add_paragraph()
                p.text = f"{str(k).replace('_', ' ').title()}: {v}"

        # Lesson slides
        bullet_layout = prs.slide_layouts[1]
        if lessons:
            for i, lesson in enumerate(lessons, 1):
                if not isinstance(lesson, dict): continue
                
                slide = prs.slides.add_slide(bullet_layout)
                
                title_keys = ["topic", "title", "name", "lesson_title", "lesson_name"]
                title = f"Lesson {i}"
                for tk in title_keys:
                    if tk in lesson:
                        title = lesson[tk]
                        break
                
                slide.shapes.title.text = title
                body = slide.shapes.placeholders[1].text_frame
                body.clear()
                
                for k, v in lesson.items():
                    if k in title_keys: continue
                    
                    section = body.add_paragraph()
                    section.text = str(k).replace("_", " ").title()
                    section.font.bold = True
                    section.level = 0
                    
                    if isinstance(v, list):
                        for item in v[:5]:  # Limit to first 5 items per slide
                            p = body.add_paragraph()
                            if isinstance(item, dict):
                                item_str = ", ".join(f"{ik}: {iv}" for ik, iv in item.items())
                                p.text = item_str
                            else:
                                p.text = str(item)
                            p.level = 1
                    else:
                        p = body.add_paragraph()
                        p.text = str(v)[:500]  # Truncate long text
                        p.level = 1
        else:
            slide = prs.slides.add_slide(bullet_layout)
            slide.shapes.title.text = "Curriculum Content"
            body = slide.shapes.placeholders[1].text_frame
            body.text = json.dumps(data, indent=2)[:1000] + "..."

