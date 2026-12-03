"""
Test suite for Gemini response parsing.

These tests verify response parsing and data extraction functionality.
"""

import json

import pytest


class TestJSONParser:
    """Test JSON response parsing."""

    def test_parse_valid_json(self):
        """Test parsing valid JSON response."""
        from src.services.parsers.json_parser import parse_json_response

        response = json.dumps(
            {"result": "success", "data": {"key": "value"}, "items": [1, 2, 3]}
        )

        result = parse_json_response(response)

        assert result["result"] == "success"
        assert result["data"]["key"] == "value"
        assert len(result["items"]) == 3

    def test_parse_json_with_markdown(self):
        """Test parsing JSON embedded in markdown."""
        from src.services.parsers.json_parser import parse_json_response

        response = """
        Here is the analysis:
        
        ```json
        {
            "analysis": "complete",
            "score": 0.95
        }
        ```
        
        Additional text here
        """

        result = parse_json_response(response)

        assert result["analysis"] == "complete"
        assert result["score"] == 0.95

    def test_parse_invalid_json(self):
        """Test handling of invalid JSON."""
        from src.services.parsers.json_parser import parse_json_response

        response = "This is not JSON"

        with pytest.raises(ValueError) as exc_info:
            parse_json_response(response)

        assert "Invalid JSON" in str(exc_info.value)

    def test_validate_json_schema(self):
        """Test JSON schema validation."""
        from src.services.parsers.json_parser import validate_schema

        data = {"title": "Test", "items": ["a", "b"], "count": 2}

        schema = {"title": str, "items": list, "count": int}

        assert validate_schema(data, schema) is True

        # Missing field
        incomplete_data = {"title": "Test"}
        assert validate_schema(incomplete_data, schema) is False

    def test_extract_nested_json(self):
        """Test extraction of nested JSON structures."""
        from src.services.parsers.json_parser import extract_nested

        data = {"level1": {"level2": {"level3": {"value": "deep"}}}}

        result = extract_nested(data, "level1.level2.level3.value")
        assert result == "deep"

        # Non-existent path
        result = extract_nested(data, "level1.missing.path", default="not found")
        assert result == "not found"
