import os
import json
import pytest
from unittest.mock import patch
from weather import WeatherClient, get_weather_tool

# Mock response class to simulate HTTP responses without making real API calls
class MockResp:
    def __init__(self, payload, status=200):
        # Store the JSON payload that will be returned
        self._p = payload
        # Store the HTTP status code (defaults to 200 OK)
        self.status_code = status
    
    def raise_for_status(self):
        # Simulate the requests library's error handling behavior
        # Raises an exception if status code indicates an error (>= 400)
        if self.status_code >= 400:
            raise RuntimeError("HTTP error")
    
    def json(self):
        # Return the stored payload as if parsing JSON from response body
        return self._p

# Test the WeatherClient class's get_weather method
@patch("requests.Session.get")  # Mock the requests.Session.get method to avoid real HTTP calls
def test_weather_client(mock_get, monkeypatch):
    # Set a dummy API key in the environment to satisfy API key requirements
    monkeypatch.setenv("OWM_API_KEY", "DUMMY")
    
    # Create mock weather API response payload matching OpenWeatherMap format
    payload = {
        "name": "Toronto",
        "main": {"temp": 21.5, "feels_like": 20.2, "humidity": 55},
        "weather": [{"description": "clear sky"}],
        "wind": {"speed": 3.6},
    }
    
    # Configure the mock to return our fake response when get() is called
    mock_get.return_value = MockResp(payload)
    
    # Create a WeatherClient instance and fetch weather data
    client = WeatherClient()
    data = client.get_weather("Toronto")
    
    # Verify the returned data contains expected city name
    assert data["city"] == "Toronto"
    # Verify temperature in Celsius is included in the processed data
    assert "temp_c" in data

# Test the get_weather_tool function wrapper
@patch("requests.Session.get")  # Mock the requests.Session.get method
def test_get_weather_tool(mock_get, monkeypatch):
    # Set a dummy API key in the environment
    monkeypatch.setenv("OWM_API_KEY", "DUMMY")
    
    # Create mock weather API response for Montreal
    payload = {
        "name": "Montreal",
        "main": {"temp": 18.0, "feels_like": 17.0, "humidity": 60},
        "weather": [{"description": "few clouds"}],
        "wind": {"speed": 2.3},
    }
    
    # Configure the mock to return our fake response
    mock_get.return_value = MockResp(payload)
    
    # Invoke the weather tool with a city parameter
    out = get_weather_tool.invoke({"city": "Montreal"})
    
    # Verify the output string contains the expected city name
    assert "Weather in Montreal" in out