import re
import asyncio
import torch
import io
import base64
from playwright.async_api import async_playwright
from sentence_transformers import SentenceTransformer, util
import easyocr
import speech_recognition as sr
import pyttsx3
from transformers import CLIPProcessor, CLIPModel, BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import numpy as np

# -------------------------------
# Voice Interface
# -------------------------------
class VoiceInterface:
    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.tts_engine = pyttsx3.init()
        self.wake_word = "agent"

    def listen(self):
        """Listen for user speech and return transcribed text"""
        with sr.Microphone() as source:
            print("🎙 Listening...")
            audio = self.recognizer.listen(source)
        try:
            command = self.recognizer.recognize_google(audio)
            print(f"🗣 Heard: {command}")
            return command.lower()
        except sr.UnknownValueError:
            return ""
        except sr.RequestError:
            return ""

    def speak(self, text):
        """Convert text to speech"""
        print(f"🤖 Agent: {text}")
        self.tts_engine.say(text)
        self.tts_engine.runAndWait()

    def detect_wake_word(self, text):
        return self.wake_word in text

# -------------------------------
# Vision + Language Perception
# -------------------------------
class VisionLanguagePerceptionModule:
    def __init__(self):
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        self.blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

    def analyze_ui(self, screenshot_path):
        image = Image.open(screenshot_path)
        clip_inputs = self.clip_processor(images=image, return_tensors="pt")
        clip_features = self.clip_model.get_image_features(**clip_inputs)

        blip_inputs = self.blip_processor(image, return_tensors="pt")
        caption_ids = self.blip_model.generate(**blip_inputs)
        caption = self.blip_processor.decode(caption_ids[0], skip_special_tokens=True)

        return clip_features, caption

# -------------------------------
# OCR for text on UI
# -------------------------------
class AdvancedOCRModule:
    def __init__(self):
        self.reader = easyocr.Reader(["en"])

    def extract_text_with_coordinates(self, screenshot_path):
        """Extract text with bounding box coordinates"""
        result = self.reader.readtext(screenshot_path)
        text_elements = []
        for (bbox, text, confidence) in result:
            if confidence > 0.5:  # Only high-confidence text
                # Calculate center point of bounding box
                x_coords = [point[0] for point in bbox]
                y_coords = [point[1] for point in bbox]
                center_x = sum(x_coords) / len(x_coords)
                center_y = sum(y_coords) / len(y_coords)
                
                text_elements.append({
                    'text': text,
                    'center_x': center_x,
                    'center_y': center_y,
                    'confidence': confidence,
                    'bbox': bbox
                })
        return text_elements

# -------------------------------
# Element Embedding Module
# -------------------------------
class ElementEmbeddingModule:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def encode_element(self, element_text, visual_features=None):
        text_embedding = self.model.encode(element_text, convert_to_tensor=True)
        if visual_features is not None:
            return torch.cat((text_embedding, visual_features), dim=-1)
        return text_embedding

    def encode_elements_batch(self, element_texts):
        """Encode multiple elements at once for efficiency"""
        return self.model.encode(element_texts, convert_to_tensor=True)

# -------------------------------
# Instruction Encoder
# -------------------------------
class InstructionEncoder:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def encode(self, instruction):
        return self.model.encode(instruction, convert_to_tensor=True)

# -------------------------------
# Matcher
# -------------------------------
class SemanticMatcher:
    def match(self, instruction_embedding, element_embeddings, threshold=0.4):
        """Find the best matching element with lower threshold for better matching"""
        cos_scores = util.pytorch_cos_sim(instruction_embedding, element_embeddings)[0]
        best_score, best_idx = torch.max(cos_scores, dim=0)
        if best_score > threshold:
            return best_idx.item(), best_score.item()
        return None, None

    def match_with_scores(self, instruction_embedding, element_embeddings):
        """Return all matches with their scores for debugging"""
        cos_scores = util.pytorch_cos_sim(instruction_embedding, element_embeddings)[0]
        return [(i, score.item()) for i, score in enumerate(cos_scores)]

# -------------------------------
# Element Finder
# -------------------------------
class ElementFinder:
    def __init__(self, page):
        self.page = page

    async def find_clickable_elements(self):
        """Find all clickable elements on the page"""
        clickable_elements = []

        # Common clickable selectors - expanded list
        selectors = [
            'button',
            'a[href]',
            'input[type="submit"]',
            'input[type="button"]',
            '[role="button"]',
            '[onclick]',
            'div[data-testid]',
            'span[data-testid]',
            '.btn',
            '.button',
            '[tabindex="0"]',
            '[role="link"]',
            'li[role="option"]',
            'div[role="button"]',
            'span[role="button"]',
            '[data-toggle]',
            '[data-action]',
            '.clickable',
            '.link',
            '.menu-item',
            '.nav-link',
            '.tab',
            'label[for]',
            '[type="checkbox"]',
            '[type="radio"]'
        ]
        
        for selector in selectors:
            try:
                elements = await self.page.query_selector_all(selector)
                for element in elements:
                    # Check if element is visible
                    is_visible = await element.is_visible()
                    if is_visible:
                        # Get element text
                        text_content = await element.text_content()
                        inner_text = await element.inner_text() if not text_content else text_content
                        
                        # Get element attributes that might contain useful info
                        aria_label = await element.get_attribute('aria-label')
                        title = await element.get_attribute('title')
                        data_testid = await element.get_attribute('data-testid')
                        class_name = await element.get_attribute('class')
                        
                        # Combine all text sources
                        combined_text = ' '.join(filter(None, [
                            inner_text, 
                            aria_label, 
                            title, 
                            data_testid,
                            class_name
                        ]))
                        
                        if combined_text and len(combined_text.strip()) > 0:
                            # Get bounding box
                            bbox = await element.bounding_box()
                            if bbox:
                                clickable_elements.append({
                                    'element': element,
                                    'text': combined_text.strip()[:100],  # Limit text length
                                    'bbox': bbox,
                                    'center_x': bbox['x'] + bbox['width'] / 2,
                                    'center_y': bbox['y'] + bbox['height'] / 2
                                })
            except Exception as e:
                continue
        
        return clickable_elements

    async def find_input_elements(self):
        """Find all input elements on the page for typing commands"""
        input_elements = []
        
        # Input element selectors
        selectors = [
            'input[type="text"]',
            'input[type="search"]',
            'input[type="email"]',
            'input[type="password"]',
            'textarea',
            'input:not([type])',
            '[contenteditable="true"]'
        ]
        
        for selector in selectors:
            try:
                elements = await self.page.query_selector_all(selector)
                for element in elements:
                    is_visible = await element.is_visible()
                    if is_visible:
                        # Get element attributes
                        placeholder = await element.get_attribute('placeholder')
                        aria_label = await element.get_attribute('aria-label')
                        name = await element.get_attribute('name')
                        id_attr = await element.get_attribute('id')
                        class_name = await element.get_attribute('class')
                        
                        # Combine text sources
                        combined_text = ' '.join(filter(None, [
                            placeholder,
                            aria_label,
                            name,
                            id_attr,
                            class_name
                        ]))
                        
                        if combined_text and len(combined_text.strip()) > 0:
                            bbox = await element.bounding_box()
                            if bbox:
                                input_elements.append({
                                    'element': element,
                                    'text': combined_text.strip()[:100],
                                    'bbox': bbox,
                                    'center_x': bbox['x'] + bbox['width'] / 2,
                                    'center_y': bbox['y'] + bbox['height'] / 2
                                })
            except Exception as e:
                continue
        
        return input_elements

# -------------------------------
# Executor
# -------------------------------
class ActionExecutor:
    def __init__(self, page):
        self.page = page

    async def execute(self, action, target=None, value=None):
        if action == "click" and target:
            await target.click()
        elif action == "type" and target and value:
            await target.type(value)
        elif action == "scroll_down":
            await self.page.mouse.wheel(0, 500)
        elif action == "scroll_up":
            await self.page.mouse.wheel(0, -500)
        elif action == "navigate" and value:
            await self.page.goto(value)

# -------------------------------
# Agent Orchestrator
# -------------------------------
class VoiceControlledWebAgent:
    def __init__(self):
        self.voice = VoiceInterface()
        self.vision = VisionLanguagePerceptionModule()
        self.ocr = AdvancedOCRModule()
        self.embedding = ElementEmbeddingModule()
        self.encoder = InstructionEncoder()
        self.matcher = SemanticMatcher()
        self.browser = None
        self.page = None
        self.element_finder = None
        self.executor = None

    async def setup_browser(self):
        playwright = await async_playwright().start()
        self.browser = await playwright.chromium.launch(headless=False)
        self.page = await self.browser.new_page()
        # Set a user agent to avoid detection
        await self.page.set_user_agent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36")
        self.element_finder = ElementFinder(self.page)
        self.executor = ActionExecutor(self.page)

    async def take_screenshot(self):
        """Take a screenshot for analysis"""
        screenshot_bytes = await self.page.screenshot()
        return io.BytesIO(screenshot_bytes)

    async def find_and_click_element(self, instruction):
        """Find and click element based on voice instruction"""
        try:
            # Clean the instruction to extract the target element
            click_target = instruction.lower().replace("click on", "").replace("click", "").replace("press", "").replace("tap", "").strip()

            # First, try to find clickable elements using DOM
            clickable_elements = await self.element_finder.find_clickable_elements()

            if not clickable_elements:
                self.voice.speak("No clickable elements found on this page.")
                return False

            print(f"Found {len(clickable_elements)} clickable elements")
            print(f"Looking for: '{click_target}'")

            # Extract text from elements for semantic matching
            element_texts = [elem['text'].lower() for elem in clickable_elements]

            # Debug: Print all found elements
            print("Available clickable elements:")
            for i, text in enumerate(element_texts):
                print(f"  {i}: {text}")

            # Try exact/partial text match first (more reliable)
            best_match_idx = -1
            best_score = 0

            for i, element_text in enumerate(element_texts):
                # Check for exact match
                if click_target in element_text or element_text in click_target:
                    # Calculate similarity score based on length match
                    similarity = min(len(click_target), len(element_text)) / max(len(click_target), len(element_text))
                    if similarity > best_score:
                        best_score = similarity
                        best_match_idx = i

            # If no good text match, use semantic matching
            if best_match_idx == -1 or best_score < 0.5:
                instruction_embedding = self.encoder.encode(instruction)
                element_embeddings = self.embedding.encode_elements_batch([elem['text'] for elem in clickable_elements])
                best_match_idx, semantic_score = self.matcher.match(instruction_embedding, element_embeddings, threshold=0.2)
                if best_match_idx is not None:
                    best_score = semantic_score

            if best_match_idx is not None and best_match_idx >= 0:
                target_element = clickable_elements[best_match_idx]
                element_text = target_element['text']

                print(f"Best match: '{element_text}' (score: {best_score:.3f})")
                self.voice.speak(f"Clicking {element_text}")

                # Scroll element into view first
                try:
                    await target_element['element'].scroll_into_view_if_needed()
                    await asyncio.sleep(0.5)
                except:
                    pass

                # Click the element with force if needed
                try:
                    await target_element['element'].click(force=True)
                except:
                    # Fallback to coordinate clicking
                    bbox = target_element['bbox']
                    center_x = bbox['x'] + bbox['width'] / 2
                    center_y = bbox['y'] + bbox['height'] / 2
                    await self.page.mouse.click(center_x, center_y)

                await asyncio.sleep(1)  # Wait for potential page changes
                return True
            else:
                # If no good DOM match, try OCR as fallback
                print("No good DOM match found, trying OCR...")
                return await self.find_and_click_with_ocr(instruction)

        except Exception as e:
            print(f"Error in find_and_click_element: {e}")
            return await self.find_and_click_with_ocr(instruction)

    async def find_and_type_in_element(self, instruction, text_to_type):
        """Find input element and type text into it"""
        try:
            # Find input elements
            input_elements = await self.element_finder.find_input_elements()
            
            if not input_elements:
                self.voice.speak("No input fields found on this page.")
                return False

            print(f"Found {len(input_elements)} input elements")
            
            # Extract text from elements for semantic matching
            element_texts = [elem['text'] for elem in input_elements]
            
            # Debug: Print all found input elements
            print("Available input elements:")
            for i, text in enumerate(element_texts):
                print(f"  {i}: {text}")
            
            # Encode instruction and elements
            instruction_embedding = self.encoder.encode(instruction)
            element_embeddings = self.embedding.encode_elements_batch(element_texts)
            
            # Find best match
            best_idx, score = self.matcher.match(instruction_embedding, element_embeddings, threshold=0.3)
            
            if best_idx is not None:
                target_element = input_elements[best_idx]
                element_text = target_element['text']
                
                print(f"Best input match: '{element_text}' (score: {score:.3f})")
                self.voice.speak(f"Typing in {element_text}")
                
                # Click the element first to focus it
                await target_element['element'].click()
                await asyncio.sleep(0.5)
                
                # Clear existing content and type new text
                await target_element['element'].fill("")
                await target_element['element'].type(text_to_type)
                await asyncio.sleep(0.5)
                
                return True
            else:
                self.voice.speak("Could not find a matching input field.")
                return False
                
        except Exception as e:
            print(f"Error in find_and_type_in_element: {e}")
            return False

    async def find_and_click_with_ocr(self, instruction):
        """Fallback method using OCR to find elements"""
        try:
            # Clean the instruction to get target text
            click_target = instruction.lower().replace("click on", "").replace("click", "").replace("press", "").replace("tap", "").strip()

            # Take screenshot
            screenshot_buffer = await self.take_screenshot()

            # Save temporarily for OCR
            temp_path = "temp_screenshot.png"
            with open(temp_path, "wb") as f:
                f.write(screenshot_buffer.getvalue())

            # Extract text with coordinates using OCR
            text_elements = self.ocr.extract_text_with_coordinates(temp_path)

            if not text_elements:
                self.voice.speak("No text elements found on the page.")
                return False

            print(f"OCR found {len(text_elements)} text elements")

            # Try direct text matching first
            best_match = None
            best_score = 0

            for element in text_elements:
                element_text = element['text'].lower()
                # Check for partial matches
                if click_target in element_text or element_text in click_target:
                    score = min(len(click_target), len(element_text)) / max(len(click_target), len(element_text))
                    if score > best_score:
                        best_score = score
                        best_match = element

            # If no good text match, use semantic matching
            if not best_match or best_score < 0.5:
                instruction_embedding = self.encoder.encode(instruction)
                element_texts = [elem['text'] for elem in text_elements]
                element_embeddings = self.embedding.encode_elements_batch(element_texts)

                best_idx, semantic_score = self.matcher.match(instruction_embedding, element_embeddings, threshold=0.2)

                if best_idx is not None:
                    best_match = text_elements[best_idx]
                    best_score = semantic_score

            if best_match:
                element_text = best_match['text']

                print(f"OCR match: '{element_text}' (score: {best_score:.3f})")
                self.voice.speak(f"Clicking {element_text}")

                # Click at the text location
                await self.page.mouse.click(best_match['center_x'], best_match['center_y'])
                await asyncio.sleep(1)
                return True
            else:
                self.voice.speak("Could not find a matching element to click.")
                return False

        except Exception as e:
            print(f"Error in OCR fallback: {e}")
            self.voice.speak("Sorry, I couldn't find that element.")
            return False

    async def handle_search(self, instruction):
        """Handle search commands for multiple platforms"""
        query_match = re.search(
            r"search (.+?)( on (youtube|google|github|twitter|reddit|facebook|linkedin|instagram)|$)",
            instruction,
            re.IGNORECASE,
        )

        if query_match:
            query = query_match.group(1).strip()
            specified_platform = query_match.group(3)

            # Get current URL to detect platform
            current_url = self.page.url.lower()

            # Determine platform - prioritize current site if no platform specified
            if specified_platform:
                platform = specified_platform.lower()
            elif "youtube.com" in current_url:
                platform = "youtube"
            elif "google.com" in current_url:
                platform = "google"
            elif "github.com" in current_url:
                platform = "github"
            elif "twitter.com" in current_url or "x.com" in current_url:
                platform = "twitter"
            elif "reddit.com" in current_url:
                platform = "reddit"
            elif "facebook.com" in current_url:
                platform = "facebook"
            elif "linkedin.com" in current_url:
                platform = "linkedin"
            elif "instagram.com" in current_url:
                platform = "instagram"
            else:
                platform = "google"

            self.voice.speak(f"Searching for {query} on {platform}")

            # Platform-specific search handling
            if platform == "youtube" and "youtube.com" in current_url:
                # Search within YouTube if already on YouTube
                try:
                    # Try multiple YouTube search selectors
                    search_selectors = [
                        "input#search",
                        "input[id='search']",
                        "input[name='search_query']",
                        "input[placeholder*='Search']",
                        "#search-input input",
                        "form[role='search'] input"
                    ]

                    search_box = None
                    for selector in search_selectors:
                        try:
                            search_box = await self.page.wait_for_selector(selector, timeout=2000)
                            if search_box:
                                break
                        except:
                            continue

                    if search_box:
                        await search_box.click()
                        await search_box.fill("")
                        await search_box.type(query)
                        await search_box.press("Enter")
                        return True
                    else:
                        # Fallback to clicking search icon
                        await self.find_and_click_element("search")
                        await asyncio.sleep(1)
                        await self.page.keyboard.type(query)
                        await self.page.keyboard.press("Enter")
                        return True
                except Exception as e:
                    print(f"YouTube search error: {e}")

            # Default search URLs for when navigating to new platforms
            search_urls = {
                "google": ("https://www.google.com/search?q={}", "input[name='q']"),
                "youtube": ("https://www.youtube.com/results?search_query={}", "input#search"),
                "github": ("https://github.com/search?q={}", "input[name='q']"),
                "twitter": ("https://twitter.com/search?q={}", "input[data-testid='SearchBox_Search_Input']"),
                "reddit": ("https://www.reddit.com/search/?q={}", "input#header-search-bar"),
                "facebook": ("https://www.facebook.com/search/top?q={}", None),
                "linkedin": ("https://www.linkedin.com/search/results/all/?keywords={}", None),
                "instagram": ("https://www.instagram.com/explore/tags/{}/", None),
            }

            if platform in search_urls:
                url, selector = search_urls[platform]
                await self.page.goto(url.format(query.replace(" ", "+")))
                if selector:
                    try:
                        search_box = await self.page.wait_for_selector(selector, timeout=5000)
                        await search_box.fill(query)
                        await search_box.press("Enter")
                    except:
                        pass
            return True
        return False

    def is_click_command(self, instruction):
        """Check if the instruction is a click command"""
        click_keywords = [
            'click', 'press', 'tap', 'hit', 'select', 'choose',
            'open', 'go to', 'navigate to', 'access'
        ]
        return any(keyword in instruction.lower() for keyword in click_keywords)

    def is_type_command(self, instruction):
        """Check if the instruction is a type command"""
        type_keywords = ['type', 'enter', 'input', 'write', 'fill']
        return any(keyword in instruction.lower() for keyword in type_keywords)

    async def run(self):
        await self.setup_browser()
        self.voice.speak("Agent online and listening continuously. Say commands like 'open YouTube', 'search cats', or 'click on sign in button'. Say 'stop agent' to quit.")

        listening_continuously = True

        while True:
            command = self.voice.listen()
            if not command:
                continue

            instruction = command.strip()

            # Check for stop command first
            if "stop agent" in instruction.lower() or "quit agent" in instruction.lower() or "exit agent" in instruction.lower():
                self.voice.speak("Agent stopped. Goodbye.")
                await self.browser.close()
                break

            # Process any command directly (continuous mode)
            if instruction:
                # Handle searches
                if await self.handle_search(instruction):
                    continue

                # Handle open site
                url = self.extract_url_from_instruction(instruction)
                if url:
                    self.voice.speak(f"Opening {url}")
                    await self.page.goto(url)
                    continue

                # Handle scroll commands
                if "scroll down" in instruction or "scroll page down" in instruction:
                    await self.page.mouse.wheel(0, 500)
                    self.voice.speak("Scrolled down.")
                    continue
                if "scroll up" in instruction or "scroll page up" in instruction:
                    await self.page.mouse.wheel(0, -500)
                    self.voice.speak("Scrolled up.")
                    continue

                # Handle reload
                if "reload" in instruction or "refresh" in instruction:
                    await self.page.reload()
                    self.voice.speak("Page reloaded.")
                    continue

                # Handle back/forward navigation
                if "go back" in instruction or "navigate back" in instruction:
                    await self.page.go_back()
                    self.voice.speak("Navigated back.")
                    continue
                if "go forward" in instruction or "navigate forward" in instruction:
                    await self.page.go_forward()
                    self.voice.speak("Navigated forward.")
                    continue

                # Handle typing into input fields (enhanced)
                if " in " in instruction and self.is_type_command(instruction):
                    # Extract what to type and where
                    parts = instruction.split(" in ")
                    if len(parts) >= 2:
                        text_part = parts[0].strip()
                        target_field = " in ".join(parts[1:]).strip()  # Handle multiple "in" words

                        # Extract the actual text to type
                        for keyword in ['type', 'enter', 'input', 'write', 'fill']:
                            text_part = text_part.replace(keyword, "").strip()

                        if text_part and target_field:
                            success = await self.find_and_type_in_element(target_field, text_part)
                            if success:
                                self.voice.speak(f"Typed {text_part}")
                            else:
                                self.voice.speak("Could not find the input field.")
                    continue

                # Handle click commands
                if self.is_click_command(instruction):
                    success = await self.find_and_click_element(instruction)
                    if not success:
                        self.voice.speak("I couldn't find that element. Try being more specific.")
                    continue

                # Handle simple typing (when no target field is specified)
                if self.is_type_command(instruction):
                    text_to_type = instruction
                    for keyword in ['type', 'enter', 'input', 'write', 'fill']:
                        text_to_type = text_to_type.replace(keyword, "").strip()

                    if text_to_type:
                        await self.page.keyboard.type(text_to_type)
                        self.voice.speak(f"Typed {text_to_type}")
                    continue

                # Handle keyboard shortcuts
                if "press enter" in instruction:
                    await self.page.keyboard.press("Enter")
                    self.voice.speak("Pressed Enter.")
                    continue
                if "press tab" in instruction:
                    await self.page.keyboard.press("Tab")
                    self.voice.speak("Pressed Tab.")
                    continue
                if "press escape" in instruction:
                    await self.page.keyboard.press("Escape")
                    self.voice.speak("Pressed Escape.")
                    continue

                # Fallback
                self.voice.speak(f"I heard: {instruction}. Try commands like 'click on button name', 'open website', 'search something', or 'type text in field'.")

    def extract_url_from_instruction(self, instruction):
        """Detects which site to open"""
        site_keywords = {
            "youtube": "https://www.youtube.com",
            "google": "https://www.google.com",
            "twitter": "https://twitter.com",
            "github": "https://github.com",
            "reddit": "https://www.reddit.com",
            "facebook": "https://www.facebook.com",
            "instagram": "https://www.instagram.com",
            "linkedin": "https://www.linkedin.com",
            "amazon": "https://www.amazon.com",
            "netflix": "https://www.netflix.com",
            "wikipedia": "https://www.wikipedia.org",
            "stackoverflow": "https://stackoverflow.com",
        }
        
        instruction_lower = instruction.lower()
        for site, url in site_keywords.items():
            if site in instruction_lower:
                return url
        
        # Handle direct URLs
        url_match = re.search(r'(https?://[^\s]+)', instruction)
        if url_match:
            return url_match.group(1)
        
        return None

# -------------------------------
# Entry Point
# -------------------------------
if __name__ == "__main__":
    agent = VoiceControlledWebAgent()
    asyncio.run(agent.run())