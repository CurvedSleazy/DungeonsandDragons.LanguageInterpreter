#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
D&D Interpreter Game - Converted from .ipynb
"""

# ========== IMPORTS ==========
# All imports consolidated from various notebook cells
import os
import re
import json
import random
import requests  # Note: This import was present but not used in the game logic
from typing import Dict, List, Optional, Any
from dataclasses import dataclass

import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet
from nltk import pos_tag

# ========== NLTK DOWNLOADS ==========
# Ensures required NLTK data packages are available
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)

try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger', quiet=True)

try:
    nltk.data.find('taggers/averaged_perceptron_tagger_eng')
except LookupError:
    nltk.download('averaged_perceptron_tagger_eng', quiet=True)

try:
    nltk.data.find('corpora/omw-1.4')
except LookupError:
    nltk.download('omw-1.4', quiet=True)


# ========== GLOBAL CONFIGURATION & CONSTANTS ==========

# --- Path Configuration ---
# IMPORTANT: Adjust this path to point to the directory where your
# class JSON files (barbarian.json, etc.) and scene JSON files (scene_one_data.json, etc.) are located.
# '.' means the same directory as this script.
BASE_PATH = '.'

# --- Command Dictionaries ---
TALKING_COMMANDS = {
    "talk": "CMD_TALK",
    "speak": "CMD_TALK",
    "ask": "CMD_TALK",
    "hail": "CMD_TALK"
}

ACTION_COMMANDS = {
    # Core & Movement
    "go": "CMD_MOVE", "move": "CMD_MOVE", "walk": "CMD_MOVE", "travel": "CMD_MOVE", "run": "CMD_MOVE",
    "look": "CMD_LOOK", "examine": "CMD_LOOK", "inspect": "CMD_LOOK", "observe": "CMD_LOOK", "l": "CMD_LOOK",
    "investigate": "CMD_INVESTIGATE",
    "take": "CMD_TAKE", "get": "CMD_TAKE", "grab": "CMD_TAKE", "pickup": "CMD_TAKE",
    "drop": "CMD_DROP", "leave": "CMD_DROP", "discard": "CMD_DROP",
    "use": "CMD_USE",
    # Interaction
    "give": "CMD_GIVE",
    "open": "CMD_OPEN",
    "close": "CMD_CLOSE",
    # Combat
    "attack": "CMD_ATTACK", "hit": "CMD_ATTACK", "strike": "CMD_ATTACK", "fight": "CMD_ATTACK",
    "cast": "CMD_CAST", "invoke": "CMD_CAST",
    "use skill": "CMD_SKILL", "perform": "CMD_SKILL",
    "defend": "CMD_DEFEND", "block": "CMD_DEFEND", "dodge": "CMD_DEFEND", "guard": "CMD_DEFEND",
    "flee": "CMD_FLEE", "escape": "CMD_FLEE", "retreat": "CMD_FLEE",
    # Character & Inventory
    "inventory": "CMD_INVENTORY", "i": "CMD_INVENTORY", "bag": "CMD_INVENTORY", "items": "CMD_INVENTORY",
    "equip": "CMD_EQUIP", "wear": "CMD_EQUIP", "wield": "CMD_EQUIP",
    "unequip": "CMD_UNEQUIP", "remove": "CMD_UNEQUIP",
    "status": "CMD_STATUS", "stats": "CMD_STATUS", "character": "CMD_STATUS", "char": "CMD_STATUS",
    # System & Configuration
    "help": "CMD_HELP",
    "save": "CMD_SAVE",
    "load": "CMD_LOAD",
    "quit": "CMD_QUIT", "exit": "CMD_QUIT",
}

# Combined commands for backward compatibility
COMMANDS = {**TALKING_COMMANDS, **ACTION_COMMANDS}

PREPOSITIONS = {"on", "to", "with", "at", "from", "in", "into"}

# Define the four classes and their corresponding JSON files
CLASS_OPTIONS = {
    'Barbarian': 'barbarian.json',
    'Cleric': 'cleric.json',
    'Bard': 'bard.json',
    'Druid': 'druid.json'
}


# ========== CORE DATA STRUCTURES ==========

@dataclass
class Token:
    type: str
    lexeme: str
    line: int
    col: int
    value: Optional[Any] = None

# ========== PARSER COMMAND STRUCTURES ==========

@dataclass
class Command:
    """Base class for all commands."""
    pass

@dataclass
class TalkCommand(Command):
    """A command for talking to an NPC."""
    verb: str
    npc: str

@dataclass
class MoveCommand(Command):
    """A command for moving to a location."""
    verb: str
    location: str

@dataclass
class SimpleCommand(Command):
    """A command with just a verb (e.g., look, inventory, quit)."""
    verb: str

@dataclass
class TargetCommand(Command):
    """A command with a verb and a target (e.g., investigate <target>)."""
    verb: str
    target: str


# ========== CORE CLASSES (LEXER, PARSER, CHARACTER) ==========

class Lexer:
    def __init__(self, text: str):
        self.text = text.lower()
        self.tokens: List[Token] = []
        self.sorted_commands = sorted(COMMANDS.keys(), key=len, reverse=True)
        # Initialize lemmatizer
        self.lemmatizer = WordNetLemmatizer()

    def get_wordnet_pos(self, tag: str) -> str:
        if tag.startswith('J'):
            return wordnet.ADJ
        elif tag.startswith('V'):
            return wordnet.VERB
        elif tag.startswith('N'):
            return wordnet.NOUN
        elif tag.startswith('R'):
            return wordnet.ADV
        else:
            return wordnet.NOUN  # Default to noun

    def lemmatize_words(self, words: List[str]) -> List[str]:
        """Lemmatize a list of words based on their POS tags"""
        # Get POS tags for the words
        pos_tags = pos_tag(words)

        # Lemmatize each word based on its POS tag
        lemmatized = []
        for word, tag in pos_tags:
            wordnet_pos = self.get_wordnet_pos(tag)
            lemmatized_word = self.lemmatizer.lemmatize(word, wordnet_pos)
            lemmatized.append(lemmatized_word)

        return lemmatized

    def tokenize(self) -> List[Token]:
        line_num = 1
        # Extract words (preserve quoted strings)
        raw_words = re.findall(r'\"[^\"]*\"|\\S+', self.text)

        # Build a set of all command keywords (for protection from lemmatization)
        command_keywords = set()
        for cmd in COMMANDS.keys():
            command_keywords.update(cmd.split())
        command_keywords.update(PREPOSITIONS)

        # Separate quoted strings and command keywords from words to lemmatize
        protected_indices = set()
        for i, word in enumerate(raw_words):
            # Protect quoted strings
            if word.startswith('\"') and word.endswith('\"'):
                protected_indices.add(i)
            # Protect command keywords
            elif word in command_keywords:
                protected_indices.add(i)

        # Lemmatize only non-protected words (objects, NPCs, locations)
        words_to_lemmatize = [w for i, w in enumerate(raw_words) if i not in protected_indices]

        words = raw_words.copy()  # Create a copy to modify
        if words_to_lemmatize:
            lemmatized = self.lemmatize_words(words_to_lemmatize)

            # Reconstruct the words list with lemmatized versions
            lemmatized_idx = 0
            for i in range(len(words)):
                if i not in protected_indices:
                    words[i] = lemmatized[lemmatized_idx]
                    lemmatized_idx += 1

        col_num = 1
        word_idx = 0

        while word_idx < len(words):
            word = words[word_idx]
            matched_command = None

            # First, check for talking commands with prepositions
            if word in TALKING_COMMANDS:
                # Check if next word is a preposition (to, with, etc.)
                if (word_idx + 1 < len(words) and
                        words[word_idx + 1] in PREPOSITIONS):
                    # This is a talking command with preposition
                    self.tokens.append(Token(TALKING_COMMANDS[word], word, line_num, col_num))
                    word_idx += 1
                    col_num += len(word) + 1
                    continue
                else:
                    # This is a talking command without preposition
                    self.tokens.append(Token(TALKING_COMMANDS[word], word, line_num, col_num))
                    word_idx += 1
                    col_num += len(word) + 1
                    continue

            # Try to match multi-word action commands first
            for command in self.sorted_commands:
                command_parts = command.split()
                if len(command_parts) > 1:
                    lookahead = words[word_idx : word_idx + len(command_parts)]
                    # Check if the lookahead matches the command
                    if " ".join(lookahead) == command:
                        matched_command = command
                        break

            if matched_command:
                self.tokens.append(Token(COMMANDS[matched_command], matched_command, line_num, col_num))
                word_idx += len(matched_command.split())
                col_num += len(matched_command) + 1
                continue

            # Check for single-word action commands
            if word in ACTION_COMMANDS:
                self.tokens.append(Token(ACTION_COMMANDS[word], word, line_num, col_num))
            elif word.isdigit():
                self.tokens.append(Token("NUMBER", word, line_num, col_num, value=int(word)))
            elif word in PREPOSITIONS:
                self.tokens.append(Token("PREPOSITION", word, line_num, col_num))
            else:
                clean_word = word.strip('\"')
                self.tokens.append(Token("IDENTIFIER", clean_word, line_num, col_num, value=clean_word))

            col_num += len(word) + 1
            word_idx += 1

        self.tokens.append(Token("EOF", "", line_num, col_num))
        return self.tokens

class Parser:
    def __init__(self, tokens: List[Token]):
        self.tokens = tokens
        self.current = 0

    def parse(self) -> Optional[Command]:
        if self.is_at_end():
            return None

        token = self.peek()

        if token.type == "CMD_TALK":
            return self.parse_talk_command()

        if token.type == "CMD_MOVE":
            return self.parse_move_command()

        if token.type == "CMD_INVESTIGATE":
            return self.parse_target_command(token.lexeme)

        # Handle "look at <target>"
        if token.type == "CMD_LOOK" and self.peek_next().type == "PREPOSITION":
             return self.parse_target_command("look_at") # Use a unique verb

        # Handle simple commands (look, inventory, quit, etc.)
        if token.type.startswith("CMD_"):
            return SimpleCommand(verb=token.lexeme)

        print(f"I didn't understand '{token.lexeme}'.")
        return None

    def parse_talk_command(self) -> Optional[Command]:
        verb_token = self.advance()

        # Skip preposition (e.g., "to", "with")
        if self.peek().type == "PREPOSITION":
            self.advance()

        npc_name_parts = []
        while self.peek().type == "IDENTIFIER":
            npc_name_parts.append(self.advance().lexeme)

        if not npc_name_parts:
            print("Who do you want to talk to?")
            return None

        return TalkCommand(verb=verb_token.lexeme, npc=" ".join(npc_name_parts))

    def parse_move_command(self) -> Optional[Command]:
        verb_token = self.advance()

        # Skip preposition (e.g., "to")
        if self.peek().type == "PREPOSITION":
            self.advance()

        location_parts = []
        while self.peek().type == "IDENTIFIER":
            location_parts.append(self.advance().lexeme)

        if not location_parts:
            print("Where do you want to go?")
            return None

        return MoveCommand(verb=verb_token.lexeme, location=" ".join(location_parts))

    def parse_target_command(self, verb: str) -> Optional[Command]:
        self.advance() # Consume the command (e.g., "investigate" or "look")

        # Skip preposition (e.g., "at")
        if self.peek().type == "PREPOSITION":
            self.advance()

        target_parts = []
        while self.peek().type == "IDENTIFIER":
            target_parts.append(self.advance().lexeme)

        if not target_parts:
            print(f"What do you want to {verb}?")
            return None

        return TargetCommand(verb=verb, target=" ".join(target_parts))

    # Helper methods
    def peek(self) -> Token:
        return self.tokens[self.current]

    def peek_next(self) -> Token:
        if self.current + 1 >= len(self.tokens):
            return self.tokens[-1] # EOF
        return self.tokens[self.current + 1]

    def advance(self) -> Token:
        if not self.is_at_end():
            self.current += 1
        return self.tokens[self.current - 1]

    def is_at_end(self) -> bool:
        return self.peek().type == "EOF"

class DnDCharacterClass:
    def __init__(self, class_name: str, json_file_name: str = None):
        self.name = class_name

        # ========== CORE FRAMEWORK (not character-specific) ==========
        # Skill-to-ability mapping is constant across all characters
        self.skill_to_ability = {
            'acrobatics': 'dexterity',
            'animal_handling': 'wisdom',
            'arcana': 'intelligence',
            'athletics': 'strength',
            'deception': 'charisma',
            'history': 'intelligence',
            'insight': 'wisdom',
            'intimidation': 'charisma',
            'investigation': 'intelligence',
            'medicine': 'wisdom',
            'nature': 'intelligence',
            'perception': 'wisdom',
            'performance': 'charisma',
            'persuasion': 'charisma',
            'religion': 'intelligence',
            'sleight_of_hand': 'dexterity',
            'stealth': 'dexterity',
            'survival': 'wisdom'
        }

        # Base proficiency bonus (could also come from JSON based on level)
        self.proficiency_bonus = 2

        # Initialize ALL character-specific data as empty/None
        # JSON will populate everything below
        self.hit_die = None
        self.proficiencies = None
        self.saving_throws = None
        self.starting_equipment = None
        self.subclasses = None
        self.spells = None
        self.features = None
        self.special_abilities = None
        self.ability_scores = None
        self.skill_proficiencies = None

        # Special resources - initialize as None, JSON will set actual values
        self.rage_uses = None
        self.bardic_inspiration_uses = None
        self.channel_divinity_uses = None
        self.wild_shape_uses = None

        # Load character data from JSON if provided
        if json_file_name:
            # Use the global BASE_PATH constant
            json_file_path = os.path.join(BASE_PATH, json_file_name)
            self.load_from_json(json_file_path)

    def load_from_json(self, json_file_path: str):
        """Load complete character data from JSON file - this builds the entire character"""
        try:
            with open(json_file_path, 'r') as file:
                character_data = json.load(file)

            # Load ALL character data from JSON - removed the initialized hardcoded values | waste of memory
            self.name = character_data['name']  # Required field
            self.hit_die = character_data['hit_die']
            self.saving_throws = character_data['saving_throws']
            self.proficiencies = character_data['proficiencies']
            self.starting_equipment = character_data['starting_equipment']
            self.subclasses = character_data.get('subclasses', [])
            self.features = character_data['features']
            self.spells = character_data.get('spells', [])
            self.special_abilities = character_data.get('special_abilities', {})

            # Ability scores - JSON must provide all 6 abilities
            self.ability_scores = character_data['ability_scores']

            # Skill proficiencies - build the proficiency dictionary
            self.skill_proficiencies = {}
            json_skill_proficiencies = character_data.get('skill_proficiencies', [])
            for skill in json_skill_proficiencies:
                if skill in self.skill_to_ability:
                    self.skill_proficiencies[skill] = True

            # Load special class resources - JSON provides actual values
            self.rage_uses = character_data.get('rage_uses')
            self.bardic_inspiration_uses = character_data.get('bardic_inspiration_uses')
            self.channel_divinity_uses = character_data.get('channel_divinity_uses')
            self.wild_shape_uses = character_data.get('wild_shape_uses')

        except FileNotFoundError:
            print(f"Error: Character file {json_file_path} not found.")
            raise  # Re-raise to indicate character creation failed
        except KeyError as e:
            print(f"Error: Missing required field in character JSON: {e}")
            raise
        except Exception as e:
            print(f"Error loading character data from JSON: {e}")
            raise

    # ========== MODIFIER METHODS ==========
    def get_ability_modifier(self, ability: str) -> int:
        """Calculate modifier from ability score: (score - 10) // 2"""
        if self.ability_scores is None:
            return 0
        score = self.ability_scores.get(ability, 10)
        return (score - 10) // 2

    def get_skill_modifier(self, skill: str) -> int:
        """Calculate skill modifier: ability_mod + proficiency_bonus (if proficient)"""
        if self.ability_scores is None or self.skill_proficiencies is None:
            return 0

        ability = self.skill_to_ability.get(skill, 'strength')
        ability_mod = self.get_ability_modifier(ability)

        if self.skill_proficiencies.get(skill, False):
            return ability_mod + self.proficiency_bonus
        else:
            return ability_mod

    def get_saving_throw_modifier(self, ability: str) -> int:
        """Calculate saving throw modifier: ability_mod + proficiency_bonus (if proficient)"""
        if self.ability_scores is None or self.saving_throws is None:
            return 0

        ability_mod = self.get_ability_modifier(ability)

        if ability.capitalize() in self.saving_throws:
            return ability_mod + self.proficiency_bonus
        else:
            return ability_mod

    def set_ability_score(self, ability: str, score: int):
        """Set a specific ability score (with validation)"""
        if self.ability_scores and ability in self.ability_scores and 1 <= score <= 30:
            self.ability_scores[ability] = score

    def add_skill_proficiency(self, skill: str):
        """Add proficiency in a specific skill"""
        if self.skill_proficiencies is not None and skill in self.skill_to_ability:
            self.skill_proficiencies[skill] = True

    # ========== SPECIAL ABILITY METHODS ==========
    def rage(self):
        """Barbarian's rage ability"""
        if hasattr(self, 'rage_uses') and self.rage_uses is not None and self.rage_uses > 0:
            self.rage_uses -= 1
            return f"{self.name} enters a rage! {self.special_abilities.get('rage', '')}"
        return "No rages remaining!"

    def bardic_inspiration(self):
        """Bard's Bardic Inspiration ability"""
        if hasattr(self, 'bardic_inspiration_uses') and self.bardic_inspiration_uses is not None and self.bardic_inspiration_uses > 0:
            self.bardic_inspiration_uses -= 1
            return f"{self.name} inspires an ally! {self.special_abilities.get('bardic_inspiration', '')}"
        return "No Bardic Inspiration uses remaining!"

    def turn_undead(self):
        """Cleric's Turn Undead ability"""
        if hasattr(self, 'channel_divinity_uses') and self.channel_divinity_uses is not None and self.channel_divinity_uses > 0:
            self.channel_divinity_uses -= 1
            return f"{self.name} presents holy symbol! {self.special_abilities.get('turn_undead', '')}"
        return "No Channel Divinity uses remaining!"

    def wild_shape(self, creature: str = "wolf"):
        """Druid's Wild Shape ability"""
        if hasattr(self, 'wild_shape_uses') and self.wild_shape_uses is not None and self.wild_shape_uses > 0:
            self.wild_shape_uses -= 1
            return f"{self.name} transforms into a {creature}! {self.special_abilities.get('wild_shape', '')}"
        return "No Wild Shape uses remaining!"

    # ========== DISPLAY METHODS ==========
    def display_abilities(self):
        """Display all ability scores and modifiers"""
        if self.ability_scores is None:
            print("No ability scores loaded.")
            return

        print(f"\n=== {self.name.upper()} ABILITY SCORES ===")
        for ability, score in self.ability_scores.items():
            modifier = self.get_ability_modifier(ability)
            sign = "+" if modifier >= 0 else ""
            print(f"{ability.title():15} {score:2} ({sign}{modifier})")

    def display_skills(self):
        """Display all skills and their modifiers"""
        if self.ability_scores is None or self.skill_proficiencies is None:
            print("No skill data loaded.")
            return

        print(f"\n=== {self.name.upper()} SKILLS ===")
        for skill in sorted(self.skill_to_ability.keys()):
            modifier = self.get_skill_modifier(skill)
            proficient = "✓" if self.skill_proficiencies.get(skill, False) else " "
            sign = "+" if modifier >= 0 else ""
            print(f"{proficient} {skill.title():18} {sign}{modifier:2}")

    def display(self):
        """Display complete character information"""
        if self.hit_die is None:
            print("Character data not properly loaded.")
            return

        print(f"\n=== {self.name.upper()} ===")
        print(f"Hit Die: {self.hit_die}")
        print(f"Saving Throws: {', '.join(self.saving_throws)}")
        print(f"Proficiencies: {', '.join(self.proficiencies[:5])}...")
        print(f"Starting Equipment: {', '.join(self.starting_equipment[:3])}...")

        if self.features:
            print("Features:")
            for feature in self.features[:3]:
                print(f"  - {feature}")

        if self.spells:
            print("Spells:")
            for spell in self.spells[:3]:
                if isinstance(spell, dict):
                    print(f"  - {spell.get('name', 'Unknown')} (Level {spell.get('level', 0)})")
                else:
                    print(f"  - {spell}")

        # Display available special resources
        if self.rage_uses is not None and self.rage_uses > 0:
            print(f"Rage uses: {self.rage_uses}")
        if self.bardic_inspiration_uses is not None and self.bardic_inspiration_uses > 0:
            print(f"Bardic Inspiration uses: {self.bardic_inspiration_uses}")
        if self.channel_divinity_uses is not None and self.channel_divinity_uses > 0:
            print(f"Channel Divinity uses: {self.channel_divinity_uses}")
        if self.wild_shape_uses is not None and self.wild_shape_uses > 0:
            print(f"Wild Shape uses: {self.wild_shape_uses}")


# ========== GAME HELPER & UTILITY FUNCTIONS ==========

def get_dice_art(roll: int) -> str:
    """Generates ASCII art for a dice roll."""

    # Center the roll number (1 or 2 digits) inside a 5-char width
    roll_str = str(roll).center(5)

    dice_art = [
        "   .-------.   ",
        "  /       /|  ",
        " /_______/ |  ",
        " |       | |  ",
        f" |{roll_str}| /   ",
        " |       |/   ",
        " '-------'    "
    ]
    return "\n".join(dice_art)

def handle_check(
    check_data: dict,
    data: dict,
    game_state: dict,
    scene_data: dict
) -> Optional[str]:

    # Extract check parameters
    check_type = check_data.get('type', 'unknown')
    dc = check_data.get('dc', 10)

    # Get character modifier (placeholder for future enhancement)
    modifier = 0

    # Roll d20
    roll = random.randint(1, 20)
    total = roll + modifier

    # Determine success/failure
    is_success = total >= dc

    # Print check attempt
    print(f"\n{'='*50}")
    print(f"Attempting a {check_type.upper()} check (DC {dc}).")

    print(get_dice_art(roll))

    if modifier != 0:
        print(f"You rolled a {roll} + {modifier} (modifier) = {total}.")
    else:
        # Simplified the print message to just show the roll
        print(f"Roll: {roll}")
    print(f"{'='*50}")

    # Get NPC name for response (if available)
    npc_name = scene_data.get('character', {}).get('name', 'NPC')

    # Print result and response
    if is_success:
        response = check_data.get('success_response', data.get('success_response', '... (Success)'))
        print(f"✓ SUCCESS!")
        print(f"{npc_name}: {response}")
    else:
        response = check_data.get('failure_response', data.get('failure_response', '... (Failure)'))
        print(f"✗ FAILURE!")
        print(f"{npc_name}: {response}")

    print(f"{'='*50}\n")

    # Return next scene (same for both success/failure in your current design)
    return data.get('next_scene')

def handle_dialogue_choice(choice_number: int, scene_data: dict, game_state: dict) -> Optional[str]:

    choice_key = f"option_{choice_number}"
    dialogue_options = scene_data.get('dialogue', {})

    if choice_key in dialogue_options:
        option_data = dialogue_options[choice_key]

        # Show what the player says
        print(f"\nYou say: {option_data.get('text', '')}")

        # Special handling: location requirement without immediate scene transition
        if option_data.get('next_scene') and option_data.get('location_required'):
            # Announce NPC response
            npc_name = scene_data.get('character', {}).get('name', 'NPC')
            print(f"{npc_name}: {option_data.get('response', '...')}")

            # Store required location (normalized)
            scene_data['required_location'] = option_data.get('location_required').lower()
            print(f"\n(You must travel to {scene_data['required_location']} to proceed.)")
            print(f"Try: go to {scene_data['required_location']}")
            return None

        # Handle skill checks (persuasion, intimidation, deception, etc.)
        check_data = option_data.get('check')
        if check_data:
            # Use the generalized check handler
            return handle_check(check_data, option_data, game_state, scene_data)

        # No check - just a standard response
        else:
            npc_name = scene_data.get('character', {}).get('name', 'NPC')
            print(f"{npc_name}: {option_data.get('response', '...')}")
            return option_data.get('next_scene')

    else:
        print("That is not a valid dialogue option.")
        return None

def handle_choice_or_action(
    identifier: str,
    scene_data: dict,
    game_state: dict,
    interaction_type: str
) -> Optional[str]:

    data = None
    player_action = None

    # Get the appropriate data based on interaction type
    if interaction_type == 'dialogue':
        options = scene_data.get('dialogue', {})\
        key = f"option_{identifier}"
        data = options.get(key)
        player_action = data.get('text') if data else None

    elif interaction_type == 'investigation':
        # This was the old logic that was failing for scene_two.json
        interactables = scene_data.get('interactables', {})
        # Find matching interactable by searching through names
        for obj_name, obj_data in interactables.items():
            # Match against the identifier (e.g., "desk", "chest")
            if identifier.lower() in obj_data.get('names', []):
                data = obj_data
                player_action = obj_data.get('examine_response')
                break

    # Validate that we found valid data
    if not data:
        if interaction_type == 'dialogue':
            print("That is not a valid dialogue option.")
        else:
            print("You don't see anything special about that.")
        return None

    # Show player action/examination result
    if player_action:
        print(f"\n{player_action}")

    # Handle checks (works for both dialogue and investigation)
    # Check both 'check' (dialogue) and 'skill_check' (investigation) keys
    check_data = data.get('check') or data.get('skill_check')

    if check_data:
        # Use the generalized check handler
        return handle_check(check_data, data, game_state, scene_data)

    # No check - just show response and return next scene
    else:
        response = data.get('response') or data.get('examine_response')
        if response and response != player_action:  # Avoid duplicate printing
            npc_name = scene_data.get('character', {}).get('name', '')
            if npc_name and interaction_type == 'dialogue':
                print(f"{npc_name}: {response}")
            else:
                print(response)

        return data.get('next_scene')

def handle_talk_command(cmd, scene_data: dict) -> bool:

    npc_to_talk = getattr(cmd, "npc", "").lower()
    scene_npc_name = scene_data.get('character', {}).get('name', '').lower()

    if npc_to_talk and npc_to_talk in scene_npc_name:
        print(f"\nYou initiate dialogue with {scene_data['character']['name']}:")
        return True  # Indicate that dialogue was initiated
    else:
        print(f"You can't seem to talk to '{getattr(cmd, 'npc', '')}' here.")
        return False # Indicate that dialogue was not initiated

def execute_scene_check(check_data: dict, game_state: dict) -> Optional[str]:

    check_type = check_data.get('type', 'unknown')
    dc = check_data.get('dc', 10)

    # Get character modifier
    # Use the character's actual skill modifier
    modifier = 0
    if game_state.get("character"):
        modifier = game_state["character"].get_skill_modifier(check_type)
    else:
        # Fallback to old game_state['skills'] if character object is missing
        modifier = game_state.get('skills', {}).get(check_type, 0)


    # Roll d20
    roll = random.randint(1, 20)
    total = roll + modifier

    # Determine success/failure
    is_success = total >= dc

    # Print check attempt
    print(f"\n{'='*50}")
    print(f"Attempting a {check_type.upper()} check (DC {dc}).")
    print(get_dice_art(roll))
    print(f"Roll: {roll} + {modifier} (modifier) = {total}")
    print(f"{'='*50}")

    result_data = {}
    if is_success:
        print(f"✓ SUCCESS!")
        result_data = check_data.get('success', {})
    else:
        print(f"✗ FAILURE!")
        result_data = check_data.get('failure', {})

    # Print the descriptive text
    if 'description' in result_data:
        print(result_data['description'])

    # Process rewards (for success)
    rewards = result_data.get('rewards', {})
    if 'inventory_add' in rewards:
        for item_name in rewards['inventory_add']:
            if item_name not in game_state['inventory']:
                game_state['inventory'].append(item_name)
                print(f"You obtained: {item_name}")
            else:
                print(f"You already have {item_name}.")

    if 'state_changes' in rewards:
        for key, value in rewards['state_changes'].items():
            # Use game_state['flags'] to store arbitrary key/value pairs
            current_value = game_state['flags'].get(key, 0)
            game_state['flags'][key] = current_value + value
            print(f"Your knowledge of '{key}' has increased.")

    # Return a trigger if one exists (e.g., for an encounter)
    return result_data.get('trigger')


# ========== STUBS FOR MISSING BATTLE CODE ==========
# The battle_scene_three function calls these, but they weren't
# defined in the notebook. These stubs are required to make the
# script runnable.

def roll_initiative() -> bool:
    """Placeholder: Determine if player goes first."""
    print("Rolling initiative... Player goes first!")
    return True  # Player always goes first for this stub

def parse_damage(damage_str: str) -> int:
    """Placeholder: Parse damage strings like '1d8+1'."""
    # Simple stub for "1d8+1"
    if damage_str == "1d8+1":
        return random.randint(1, 8) + 1
    # Simple stub for "1d6"
    elif damage_str == "1d6":
        return random.randint(1, 6)
    return 5 # Default damage

class ClockworkThug:
    """Placeholder stub for the enemy in battle_scene_three."""
    def __init__(self, name: str):
        self.name = name
        self.hp = 15
        self.ac = 12
        self.attack_bonus = 2
        self.damage = "1d6"
        self.has_steam_burst = False

    def attack(self, player_ac: int) -> int:
        """Simulate the thug's attack."""
        roll = random.randint(1, 20)
        total = roll + self.attack_bonus
        print(f"{self.name} attacks! Roll: {roll} + {self.attack_bonus} = {total}")

        if total >= player_ac:
            dmg = parse_damage(self.damage)
            print(f"Hit! You take {dmg} damage.")
            return dmg
        else:
            print(f"{self.name} misses!")
            return 0

    def steam_burst(self) -> bool:
        """Placeholder for special ability."""
        # 50% chance to ready steam burst if not already
        if not self.has_steam_burst and random.random() < 0.5:
            return True
        return False


# ========== BATTLE & SCENE LOGIC ==========

def battle_scene_three(game_state):
    print("\n=== Scene 3: CLOCKWORK AMBUSH ===")
    print("Two clockwork thugs emerge from the shadows!\n")

    # Get character stats, or use defaults
    character = game_state.get("character")
    if character and character.ability_scores:
        player_hp = 10 + character.get_ability_modifier("constitution") * 2 + 20 # Simple HP calc
        player_ac = 10 + character.get_ability_modifier("dexterity")
        str_mod = character.get_ability_modifier("strength")
        player_atk_bonus = str_mod + character.proficiency_bonus
        player_damage = f"1d8+{str_mod}" # Assuming a decent weapon
    else:
        # Fallback defaults
        player_hp = 30
        player_ac = 14
        player_atk_bonus = 3
        player_damage = "1d8+1"

    player = {
      "name": game_state["player_name"],
      "hp": player_hp,
      "ac": player_ac,
      "attack_bonus": player_atk_bonus,
      "damage": player_damage,
    }

    thugs = [ClockworkThug("Clockwork Thug 1"), ClockworkThug("Clockwork Thug 2")]

    player_turn = roll_initiative()

    while player["hp"] > 0 and any(t.hp > 0 for t in thugs):
        if player_turn:
            #player turn
            print(f"\n--- Your Turn ---")
            print(f"\nYour HP: {player['hp']}")
            for i, t in enumerate(thugs):
                print(f"  {i+1}. {t.name}: {max(t.hp, 0)} HP")
            cmd = input("\nEnter command (attack 1, attack 2, flee): ").strip().lower()

            if cmd.startswith("attack"):
                target_idx = -1
                if "1" in cmd:
                    target_idx = 0
                elif "2" in cmd:
                    target_idx = 1
                else:
                    print("Who do you want to attack? (1 or 2)")
                    continue

                target = thugs[target_idx]

                if target.hp <= 0:
                    print(f"{target.name} is already defeated!")
                    continue

                roll = random.randint(1, 20)
                total = roll + player["attack_bonus"]
                print(get_dice_art(roll))
                print(f"You attack {target.name}! Roll: {roll} + {player['attack_bonus']} = {total}")

                if total >= target.ac:
                    dmg = parse_damage(player["damage"])
                    target.hp -= dmg
                    print(f"Hit! {target.name} takes {dmg} damage. Remaining HP: {max(target.hp, 0)}")
                else:
                    print("Miss!")

            #FLEE
            elif cmd == "flee":
                print("You attempt to flee!")
                flee_roll = random.randint(1, 20)
                dex_mod = game_state.get("character").get_skill_modifier("acrobatics") if game_state.get("character") else 0
                total = flee_roll + dex_mod
                print(get_dice_art(flee_roll))
                print(f"You roll: {flee_roll} + {dex_mod} = {total}")

                if total >= 12:
                    print("You successfully escape the ambush!")
                    # This should return to the previous scene
                    return "scene_two" # Assuming previous scene is scene_two
                else:
                    print("You stumble and fail to escape! The thugs strike while you turn to run!")
                    for t in thugs:
                        if t.hp > 0:
                            dmg = t.attack(player["ac"])
                            player["hp"] -= dmg
                    print(f"Your HP: {player['hp']}")
            
            else:
                print("Invalid command. (attack 1, attack 2, flee)")

        else:
            # ENEMY TURN
            print("\n--- Enemy Turn ---")
            for t in thugs:
                if t.hp <= 0:
                    continue

                if not t.has_steam_burst and t.steam_burst():
                    t.has_steam_burst = True
                    print(f"{t.name}'s Steam Burst is ready!")

                if t.has_steam_burst and random.random() < 0.3:  #30% chance to use it
                    print(f"{t.name} unleashes STEAM BURST!")
                    roll = random.randint(1,20)
                    # Simple DEX save DC 12
                    dex_save_mod = game_state.get("character").get_saving_throw_modifier("dexterity") if game_state.get("character") else 0
                    save_roll = random.randint(1, 20) + dex_save_mod
                    print(f"You make a Dexterity save! Roll: {save_roll} (DC 12)")
                    
                    if save_roll < 12:
                        dmg = random.randint(2, 12) # 2d6
                        player["hp"] -= dmg
                        print(f"You fail to dodge and take {dmg} fire damage! Your HP: {player['hp']}")
                    else:
                        print("You dodge the attack!")
                    t.has_steam_burst = False
                else:
                    dmg = t.attack(player["ac"])
                    player["hp"] -= dmg

        player_turn = not player_turn  # Alternate turns

    # End of battle
    if player["hp"] <= 0:
        print("\nYou collapse... The clockwork thugs stand victorious.")
        return "game_over"
    else:
        print("\nBoth thugs collapse in a shower of sparks!")
        print("You find: Broken Power Cell and 15 gold worth of brass parts")
        if "Broken Power Cell" not in game_state["inventory"]:
            game_state["inventory"].append("Broken Power Cell")
        game_state["flags"]["has_power_cell"] = True
        # This return value was "post_combat" but the run_scene_generic
        # loop expects a scene name or None. We need to find the
        # *correct* next scene ID from the JSON.
        # For now, let's just return a special value to be handled.
        return "post_combat" # The calling function must handle this


def load_scene_data(scene_name):
    """
    Loads scene data from a JSON file using the global BASE_PATH.
    """
    data_filename = f"{scene_name}_data.json"
    full_path = os.path.join(BASE_PATH, data_filename)

    print(f"Attempting to load: {full_path}")

    try:
        with open(full_path, 'r', encoding='utf-8') as file:
            scene_data = json.load(file)
            print(f"Scene data loaded successfully from {full_path}")
            return scene_data
    except FileNotFoundError:
        print(f"Error: File not found at {full_path}")
        print(f"Please make sure '{data_filename}' exists in the directory: {BASE_PATH}")
        return None
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON format in {full_path}. {e}")
        return None
    except Exception as e:
        print(f"Unexpected error loading {full_path}: {e}")
        return None

def save_game_state(game_state, current_scene, save_filename="game_save.json"):
    """Save the current game state to a JSON file"""
    try:
        # Prepare save data
        save_data = {
            "current_scene": current_scene,
            "player_name": game_state["player_name"],
            "inventory": game_state["inventory"],
            "skills": game_state["skills"],
            "flags": game_state["flags"],
            "completed_checks": list(game_state["completed_checks"]),  # Convert set to list for JSON
            "character": {}
        }
        
        # Save character object data
        char = game_state.get("character")
        if char:
            save_data["character"] = {
                "name": char.name,
                "ability_scores": char.ability_scores,
                "skill_proficiencies": char.skill_proficiencies,
                "rage_uses": char.rage_uses,
                "bardic_inspiration_uses": char.bardic_inspiration_uses,
                "channel_divinity_uses": char.channel_divinity_uses,
                "wild_shape_uses": char.wild_shape_uses,
                "hit_die": char.hit_die,
                "saving_throws": char.saving_throws,
                "proficiencies": char.proficiencies,
                "starting_equipment": char.starting_equipment,
                "features": char.features,
                "spells": char.spells,
                "special_abilities": char.special_abilities,
            }
        else:
            save_data["character"] = None

        # Write to file
        with open(save_filename, 'w', encoding='utf-8') as file:
            json.dump(save_data, file, indent=2, ensure_ascii=False)
        
        print(f"✅ Game saved successfully to '{save_filename}'!")
        return True
    except Exception as e:
        print(f"❌ Failed to save game: {e}")
        return False

def load_game_state(save_filename="game_save.json"):
    """Load a saved game state from a JSON file"""
    try:
        # Read save data
        with open(save_filename, 'r', encoding='utf-8') as file:
            save_data = json.load(file)
        
        # Reconstruct game state
        game_state = {
            "player_name": save_data["player_name"],
            "inventory": save_data["inventory"],
            "skills": save_data["skills"],
            "flags": save_data["flags"],
            "completed_checks": set(save_data["completed_checks"]),  # Convert list back to set
        }
        
        # Reconstruct character object
        char_data = save_data.get("character")
        if char_data and char_data.get("name"):
            # Create a new character object and populate it
            # Note: This relies on the saved 'name' matching a class name
            # It does not load the original JSON, only the saved state
            character = DnDCharacterClass(char_data["name"]) 
            character.ability_scores = char_data.get("ability_scores")
            character.skill_proficiencies = char_data.get("skill_proficiencies")
            character.rage_uses = char_data.get("rage_uses")
            character.bardic_inspiration_uses = char_data.get("bardic_inspiration_uses")
            character.channel_divinity_uses = char_data.get("channel_divinity_uses")
            character.wild_shape_uses = char_data.get("wild_shape_uses")
            character.hit_die = char_data.get("hit_die")
            character.saving_throws = char_data.get("saving_throws")
            character.proficiencies = char_data.get("proficiencies")
            character.starting_equipment = char_data.get("starting_equipment")
            character.features = char_data.get("features")
            character.spells = char_data.get("spells")
            character.special_abilities = char_data.get("special_abilities")
            
            game_state["character"] = character
        else:
            game_state["character"] = None
        
        current_scene = save_data["current_scene"]
        
        print(f"✅ Game loaded successfully from '{save_filename}'!")
        print(f"🎮 Continuing from Scene: {current_scene.replace('_', ' ').title()}")
        if game_state["character"]:
             print(f"👤 Playing as: {game_state['character'].name}")
        else:
            print(f"👤 Playing as: {game_state['player_name']}")
        
        return game_state, current_scene
    except FileNotFoundError:
        print(f"❌ Save file '{save_filename}' not found!")
        return None, None
    except Exception as e:
        print(f"❌ Failed to load game: {e}")
        return None, None

def print_narrative(scene_data):
    """Print the narrative for the current scene using data from JSON"""
    if scene_data is None:
        print("Cannot display narrative - scene data failed to load.")
        return False

    scene_info = scene_data.get('scene_info', {})
    narrative = scene_data.get('narrative', {})

    # Print scene title and location (skip if both are missing)
    scene_id = scene_info.get('scene_id', '')
    title = scene_info.get('title', '')

    if scene_id or title:
        display_id = scene_id if scene_id else 'Unknown'
        display_title = title if title else 'Untitled Scene'
        print(f"\n--- Scene {display_id}: {display_title} ---\n")

    # Print narrative sections in order
    if narrative.get('opening'):
        print(narrative['opening'])

    if narrative.get('environment'):
        print(narrative['environment'])

    if narrative.get('player_intro'):
        print(narrative['player_intro'])

    if narrative.get('character_intro'):
        print(f"\n{narrative['character_intro']}\n")

    # Print available locations to investigate
    locations = scene_data.get('locations', {})
    if locations:
        print("\nObvious points of interest:")
        for loc_key, loc_data in locations.items():
            # Only show locations that aren't hidden by triggers
            if not loc_data.get('requires_trigger'):
                print(f"- {loc_key.replace('_', ' ').capitalize()}: {loc_data.get('description')}")

    if narrative.get('hint'):
        print(f"{narrative['hint']}\n")

    return True

def start_dialogue_loop(scene_data, game_state):
    dialogue = scene_data.get("dialogue", {})
    if not dialogue.get("option_1"):
        print("There is no one to talk to here.")
        return None

    while True:
        print("\nDialogue options:")
        option_map = {}  # Map numbers to option keys

        # Display options and build mapping
        for i in range(1, 10):
            key = f"option_{i}"
            if key not in dialogue:
                break
            opt = dialogue[key]
            option_map[str(i)] = key
            # Map the full option text in lowercase
            option_map[opt['text'].lower()] = key
            print(f" {i}. {opt['text']}")

        choice = input("\nChoose option number or type what you want to say: ").strip().lower()

        if choice in ("back", "exit", "quit", "stop", "end"):
            print("You step away from the conversation.")
            return None

        key_to_use = None
        # Check if it's a number selection
        if choice.isdigit() and choice in option_map:
            key_to_use = option_map[choice]
        # Check if it matches an option text exactly
        elif choice in option_map:
            key_to_use = option_map[choice]
        else:
            # Try keyword matching
            best_match = None
            best_score = 0

            for i in range(1, 10):
                key = f"option_{i}"
                if key not in dialogue:
                    break
                opt = dialogue[key]
                option_text = opt['text'].lower()

                # Calculate match score
                score = 0
                user_words = set(choice.split())
                option_words = set(option_text.split())

                # Bonus for exact matches of key phrases
                if "take the job" in choice and "take the job" in option_text:
                    score += 10
                if "300" in choice and "300" in option_text:
                    score += 10
                if "gold" in choice and "gold" in option_text:
                    score += 5

                # Word overlap
                common_words = user_words.intersection(option_words)
                score += len(common_words) * 2

                if score > best_score:
                    best_score = score
                    best_match = key

            # Require a reasonable match score
            if best_match and best_score >= 2:  # At least one good match
                key_to_use = best_match
                print(f"(Selecting: {dialogue[key_to_use]['text']})")
            else:
                print("That is not a valid dialogue option. Please choose a number or rephrase.")
                continue

        # Now execute the selected option
        option_data = dialogue[key_to_use]
        print(f"\nYou say: {option_data['text']}")

        # Handle location requirement (like option 1)
        if option_data.get('next_scene') and option_data.get('location_required'):
            npc_name = scene_data.get('character', {}).get('name', 'NPC')
            print(f"{npc_name}: {option_data.get('response', '...')}")
            scene_data['required_location'] = option_data.get('location_required').lower()
            print(f"\n(You must travel to {scene_data['required_location']} to proceed.)")
            print(f"Try: go to {scene_data['required_location']}")
            # We break the dialogue loop but don't transition scenes
            break

        # Handle skill checks (like option 3)
        check_data = option_data.get('check')
        if check_data:
            next_scene = handle_check(check_data, option_data, game_state, scene_data)
            if next_scene and next_scene.startswith("scene_"):
                return next_scene
            # If no scene transition, stay in dialogue

        # No check - just response (like option 2)
        else:
            npc_name = scene_data.get('character', {}).get('name', 'NPC')
            print(f"{npc_name}: {option_data.get('response', '...')}")
            next_scene = option_data.get('next_scene')
            if next_scene and next_scene.startswith("scene_"):
                print(f"\nProceeding to {next_scene.replace('_', ' ').title()}...")
                return next_scene
            # If no scene transition, stay in dialogue for more options

def run_scene_generic(scene_name, scene_data, game_state):
    if not print_narrative(scene_data):
        return None

    # Get character reference for easier access
    character = game_state.get("character")

    # Display character info at scene start
    if character:
        print(f"\n🧙‍♂️ Playing as: {character.name}")

    # --- Combat Encounter ---
    if scene_data.get('combat_encounter'):
        # Check if combat has already been completed (e.g., via a flag)
        combat_flag = scene_data['combat_encounter'].get('completion_flag')
        if combat_flag and game_state['flags'].get(combat_flag):
            print("\nThe area is quiet. You've already dealt with the threat here.")
        else:
            print("\n⚔️ COMBAT INITIATED!")
            result = battle_scene_three(game_state)

            if result == "game_over":
                print("\n💀 GAME OVER")
                return "GAME_OVER" # Special signal to end game
            elif result == "post_combat":
                # Apply state changes from combat victory
                if combat_flag:
                    game_state['flags'][combat_flag] = True
                
                print("\n✅ Combat Complete! The workshop is now quiet.")
                print("You can continue investigating or leave.")
            elif result == "scene_two": # Fled
                print("\nYou flee back to the previous area.")
                return "scene_two" # Explicitly return to scene two


    while True:
        user_input = input("\nWhat do you do? ").strip()
        if not user_input:
            continue

        # Tokenize and parse using existing classes
        try:
            lexer = Lexer(user_input)
            tokens = lexer.tokenize()
            parser = Parser(tokens)
            cmd = parser.parse()
        except Exception as e:
            print(f"I didn't understand that. (Parsing Error: {e})")
            continue

        if cmd is None:
            continue

        # If it's a talk command (has 'npc' attribute), attempt to talk
        if hasattr(cmd, "npc"):
            started = handle_talk_command(cmd, scene_data)
            if started:
                # pass game_state to dialogue loop
                result = start_dialogue_loop(scene_data, game_state)
                if result and result.startswith("scene_"):
                    return result
                else:
                    # after dialogue finishes, return to normal input loop
                    print_narrative(scene_data) # Re-print narrative
                    continue
            else:
                continue

        # Handle other verbs
        elif hasattr(cmd, "verb"):
            verb = getattr(cmd, "verb", "").lower()
            target = getattr(cmd, "target", "").lower() # Get target
            location = getattr(cmd, "location", "").lower() # Get location
            action_handled = False

            # Handle class-specific abilities
            if character:
                if verb == "rage" and character.name.lower() == "barbarian":
                    print(character.rage())
                    action_handled = True
                elif verb in ("bardic_inspiration", "inspire") and character.name.lower() == "bard":
                    print(character.bardic_inspiration())
                    action_handled = True
                elif verb in ("turn_undead", "turn") and character.name.lower() == "cleric":
                    print(character.turn_undead())
                    action_handled = True
                elif verb == "wild_shape" and character.name.lower() == "druid":
                    creature = target if target else "wolf"
                    print(character.wild_shape(creature))
                    action_handled = True
            
            # This uses the "investigate" and "look at" commands to execute the investigation process
            if not action_handled and (verb == 'investigate' or verb == 'look_at'):
                found_location = None
                normalized_target = target.replace("_", " ")

                for loc_key, loc_data in scene_data.get('locations', {}).items():
                    normalized_loc_key = loc_key.replace("_", " ")

                    # Match "entrance" to "entrance" or "chalkboard" to "chalkboard"
                    if normalized_target == normalized_loc_key:
                        found_location = loc_key
                        break
                    # Match "door" to "entrance"
                    if normalized_target in normalized_loc_key:
                         found_location = loc_key
                         break
                    # Match "lock" to "entrance: ...broken lock"
                    if normalized_target in loc_data.get('description', '').lower():
                        found_location = loc_key
                        break

                if found_location:
                    check_ids = scene_data['locations'][found_location].get('available_checks', [])
                    if not check_ids:
                        print(f"You look at the {target}, but see nothing more of interest.")
                        action_handled = True

                    # Handles if the investigation target has already been done/investigated
                    all_checks_done = True
                    for check_id in check_ids:
                        if check_id not in game_state['completed_checks']:
                            all_checks_done = False
                            if check_id in scene_data.get('checks', {}):
                                check_data = scene_data['checks'][check_id]

                                # Execute the check using character's actual modifiers
                                trigger = execute_scene_check(check_data, game_state)

                                # Mark as completed
                                game_state['completed_checks'].add(check_id)
                                action_handled = True

                                if trigger:
                                    print(f"\n[EVENT TRIGGERED: {trigger}]\n")
                                    # Handle triggers (e.g., load scene_three)
                                    next_scene = scene_data.get('next_scenes', {}).get(trigger)
                                    if next_scene:
                                        print(f"Proceeding to {next_scene.replace('_', ' ').title()}...")
                                        return next_scene
                            else:
                                print(f"Error: Check '{check_id}' not defined in JSON.")
                        
                    if all_checks_done and check_ids:
                        print(f"You've already investigated the {target} thoroughly.")
                        action_handled = True

                if not action_handled:
                    print(f"You can't seem to investigate '{target}' here.")

                continue # End turn after investigation attempt

            # Handle "go to <location>"
            if not action_handled and location:
                required = scene_data.get('required_location')
                # Normalize the provided location token
                provided = location.lower()
                if required:
                    # Check if provided location matches the required one
                    if required == provided or required in provided or provided in required:
                        print(f"You travel to {provided}.")
                        # Determine next scene from dialogue options if available
                        next_scene_val = None
                        for opt_key, opt_data in scene_data.get('dialogue', {}).items():
                            if opt_data.get('location_required') == required:
                                next_scene_val = opt_data.get('next_scene')
                                break # Found the right option
                        
                        if next_scene_val:
                            print(f"Proceeding to {next_scene_val.replace('_', ' ').title()}...")
                            return next_scene_val
                        
                        # If no next scene found, just continue
                        scene_data.pop('required_location', None)
                        continue
                    else:
                        print(f"That doesn't seem to be the right location. The NPC said: {required}.")
                        continue
                else:
                    print(f"You can't travel to '{location}' from here.")
                continue # End turn after move attempt

            # If no action was found, try generic fallback commands
            if not action_handled:
                if verb in ("look", "l", "examine"):
                    # This is a general "look", re-print the narrative
                    print_narrative(scene_data)
                elif verb in ("inventory", "i"):
                    print("You check your inventory:")
                    if not game_state['inventory']:
                        print("- It's empty.")
                    else:
                        for item in game_state['inventory']:
                            print(f"- {item}")
                    print("\nKnowledge:")
                    if not game_state['flags']:
                         print("- You haven't learned anything crucial yet.")
                    else:
                        for key, value in game_state['flags'].items():
                            print(f"- {key.replace('_', ' ').capitalize()} (Level {value})")
                elif verb in ("status", "stats", "character"):
                    # Show character sheet
                    if character:
                        character.display()
                        character.display_abilities()
                        character.display_skills()
                    else:
                        print("No character loaded.")
                elif verb in ("help", "h"):
                    # Display help information
                    print("\n" + "="*60)
                    print(" D&D INTERPRETER - COMMAND REFERENCE")
                    print("="*60)
                    print("\n BASIC COMMANDS:")
                    print("  • Movement & Navigation:")
                    print("    - go/move/walk/travel to <location>")
                    print("  • Investigation & Exploration:")
                    print("    - investigate <target>")
                    print("    - look at <target>")
                    print("  • Interaction:")
                    print("    - talk/speak/ask/hail to <npc>")
                    print("  • Combat:")
                    print("    - attack/hit/strike/fight <target>")
                    print("    - flee/escape/retreat")
                    print("  • Character Management:")
                    print("    - inventory/i/bag/items")
                    print("    - status/stats/character")
                    print("  • System:")
                    print("    - save (save the current game)")
                    print("    - load (load a saved game)")
                    print("    - help/h (show this help)")
                    print("    - quit/exit")
                    print("\n" + "="*60)
                    print(" TIP: Use descriptive natural language commands!")
                    print("   Example: 'talk to Morris' or 'investigate entrance'")
                    print("="*60 + "\n")
                elif verb in ("save",):
                    # Save the game state
                    save_game_state(game_state, scene_name)
                elif verb in ("load",):
                    # Load the game state
                    loaded_state, loaded_scene = load_game_state()
                    if loaded_state and loaded_scene:
                        print(f"\nReturning to game...")
                        # Return special value to indicate load
                        return ("LOAD", loaded_state, loaded_scene)
                    else:
                        print(f"Could not load game. Continuing...")
                elif verb in ("quit", "exit"):
                    print("Exiting game.")
                    return "QUIT"
                else:
                    print("That action doesn't seem to do anything here.")
        else:
            print("I didn't understand that command.")


# ========== CHARACTER SELECTION & MAIN GAME LOOP ==========

def select_character_cli() -> Optional[DnDCharacterClass]:
    """
    Replaces the iPyWidgets menu with a command-line interface.
    """
    print("="*50)
    print("🎮 Select Your D&D Character Class 🎮")
    print("="*50)
    
    options_list = list(CLASS_OPTIONS.keys())
    
    while True:
        for i, name in enumerate(options_list):
            print(f" {i+1}. {name}")
        
        choice = input(f"\nChoose your class (1-{len(options_list)}) or 'q' to quit: ").strip().lower()

        if choice == 'q':
            return None
        
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(options_list):
                class_name = options_list[idx]
                json_file = CLASS_OPTIONS[class_name]
                print(f"\nLoading {class_name} from {json_file}...")
                
                try:
                    # Create and load the class object
                    char_obj = DnDCharacterClass(class_name, json_file)
                    
                    print(f"🎯 You have selected the {class_name} class!")
                    print("=" * 50)
                    
                    # Display overview
                    char_obj.display()
                    char_obj.display_abilities()
                    char_obj.display_skills()

                    confirm = input("\nConfirm this class? (yes/no): ").strip().lower()
                    if confirm in ('y', 'yes'):
                        print(f"\n✅ Selection Confirmed! Starting game as {class_name}.")
                        print("=" * 50)
                        return char_obj
                    else:
                        print("\nReturning to class selection...")
                        print("=" * 50)
                
                except Exception as e:
                    print(f"\n❌ Failed to create {class_name} character: {e}")
                    print("Please check that the JSON file exists and has the correct format.")
                    print("=" * 50)
            else:
                print(f"Invalid choice. Please enter a number between 1 and {len(options_list)}.")
        
        except ValueError:
            print("Invalid input. Please enter a number.")

def run_game():
    
    game_state = None
    current_scene = None
    
    # Check if user wants to load a saved game
    try:
        load_choice = input("Would you like to load a saved game? (yes/no): ").strip().lower()
        if load_choice in ("yes", "y"):
            game_state, current_scene = load_game_state()
            if not game_state:
                print("Failed to load game. Starting a new game...")
    except Exception as e:
        print(f"Error during load prompt: {e}. Starting a new game.")
        pass # If input fails (e.g., in notebook environment), continue with new game

    # If no game was loaded, start a new one
    if not game_state:
        print("\nStarting a new game...")
        selected_class_obj = select_character_cli()
        
        # If user quit selection
        if not selected_class_obj:
            print("No character selected. Exiting game.")
            return

        # --- Initialize persistent game state ---
        game_state = {
            "player_name": selected_class_obj.name,
            "inventory": [],
            "skills": {},  # Will be populated from character class
            "flags": {}, # For state changes like 'aether_knowledge'
            "completed_checks": set(), # To prevent re-investigating
            "character": selected_class_obj
        }

        # Populate skills from character class for backward compatibility/easy access
        character = game_state["character"]
        game_state["skills"] = {
            "persuasion": character.get_skill_modifier("persuasion"),
            "investigation": character.get_skill_modifier("investigation"),
            "intimidation": character.get_skill_modifier("intimidation"),
            "arcana": character.get_skill_modifier("arcana"),
            "perception": character.get_skill_modifier("perception"),
            "acrobatics": character.get_skill_modifier("acrobatics"),
            "athletics": character.get_skill_modifier("athletics"),
            "stealth": character.get_skill_modifier("stealth"),
            "insight": character.get_skill_modifier("insight"),
            "deception": character.get_skill_modifier("deception")
        }
        
        current_scene = "scene_one"

    # --- Main Game Loop ---
    while current_scene:
        # Load the current scene data
        scene_data = load_scene_data(current_scene)

        if scene_data is None:
            print(f"\nCannot run {current_scene} - scene data failed to load.")
            print("Game cannot continue.")
            break

        # Pass game_state to the scene runner
        next_scene = run_scene_generic(current_scene, scene_data, game_state)

        # Handle special return values
        if next_scene == "QUIT" or next_scene == "GAME_OVER":
            break # Exit the main while loop

        # Handle special LOAD return value
        if next_scene and isinstance(next_scene, tuple) and next_scene[0] == "LOAD":
            _, loaded_game_state, loaded_scene = next_scene
            # Replace game_state and current_scene with loaded values
            game_state = loaded_game_state
            current_scene = loaded_scene
            # Continue the loop to load the new scene
            continue
        
        if next_scene:
            current_scene = next_scene
        else:
            # This happens if a scene ends without a next_scene
            # (e.g., dialogue ends, fled combat with no return)
            print("\nThe story seems to have paused. Returning to previous scene.")
            # This is a fallback. Ideally, 'flee' or 'end dialogue'
            # should always return a valid next scene.
            # For this code, we'll assume it means end game.
            print("\nGame ended.")
            break

    print("\nThanks for playing!")

# ========== SCRIPT ENTRYPOINT ==========

if __name__ == "__main__":
    run_game()