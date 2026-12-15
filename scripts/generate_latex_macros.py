#!/usr/bin/env python3
"""
Generate LaTeX macros from JSON artifacts for use in Overleaf documents.
This script converts nested JSON data into LaTeX \newcommand macros with dynamic naming.
"""

import json
import os
import sys
from pathlib import Path
from datetime import datetime
import re


def sanitize_macro_name(name):
    """Convert a string to a valid LaTeX macro name."""
    # Replace non-alphanumeric characters with camelCase
    name = re.sub(r'[^a-zA-Z0-9]', ' ', str(name))
    words = name.split()
    if not words:
        return "unknown"
    
    # First word lowercase, rest capitalized (camelCase)
    result = words[0].lower()
    for word in words[1:]:
        result += word.capitalize()
    
    # LaTeX macro names cannot end with a number
    # If the name ends with a number, append a letter
    if result and result[-1].isdigit():
        result += "Value"
    
    return result


def format_value(value):
    """Format a value for LaTeX output."""
    if isinstance(value, bool):
        return "true" if value else "false"
    elif isinstance(value, (int, float)):
        if isinstance(value, float):
            # Format floats with reasonable precision
            if value == int(value):
                return str(int(value))
            else:
                return f"{value:.3f}".rstrip('0').rstrip('.')
        return str(value)
    elif isinstance(value, list):
        # Convert list to comma-separated string
        return ", ".join(str(item) for item in value)
    else:
        return str(value)


def json_to_latex_macros(data, prefix="", macros=None):
    """
    Recursively convert JSON data to LaTeX macros.
    
    Args:
        data: JSON data (dict, list, or primitive)
        prefix: Current prefix for macro names
        macros: List to accumulate macro definitions
    
    Returns:
        List of LaTeX macro definitions
    """
    if macros is None:
        macros = []
    
    if isinstance(data, dict):
        for key, value in data.items():
            new_prefix = f"{prefix}{sanitize_macro_name(key).capitalize()}" if prefix else sanitize_macro_name(key)
            
            if isinstance(value, (dict, list)) and len(str(value)) > 0:
                # Recursively process nested structures
                json_to_latex_macros(value, new_prefix, macros)
            else:
                # Create macro for primitive values
                macro_name = new_prefix
                # Ensure macro name doesn't end with a digit
                if macro_name and macro_name[-1].isdigit():
                    macro_name += "Value"
                macro_value = format_value(value)
                macros.append(f"\\newcommand{{\\{macro_name}}}{{{macro_value}}}")
    
    elif isinstance(data, list):
        # Handle lists by creating indexed macros and a count macro
        if prefix:
            # Create a count macro
            macros.append(f"\\newcommand{{\\{prefix}Count}}{{{len(data)}}}")
            
            # Create indexed macros for each item
            for i, item in enumerate(data):
                item_prefix = f"{prefix}{i+1}Value"  # Add "Value" to avoid ending with number
                if isinstance(item, (dict, list)):
                    json_to_latex_macros(item, item_prefix, macros)
                else:
                    macro_value = format_value(item)
                    macros.append(f"\\newcommand{{\\{item_prefix}}}{{{macro_value}}}")
    
    return macros


def generate_latex_file(json_files, output_file):
    """Generate a LaTeX file with macros from multiple JSON files."""
    
    all_macros = []
    metadata = {
        "generated_at": datetime.now().isoformat(),
        "source_files": json_files,
        "total_macros": 0
    }
    
    # Header
    latex_content = [
        "% Automatically generated LaTeX macros from analysis artifacts",
        f"% Generated on: {metadata['generated_at']}",
        f"% Source files: {', '.join(json_files)}",
        "%",
        "% Usage in your LaTeX document:",
        "% \\input{artifacts-macros.tex}",
        "% Then use macros like: \\dataProcessingInitialCorpusSize",
        "",
    ]
    
    # Process each JSON file
    for json_file in json_files:
        if not os.path.exists(json_file):
            print(f"Warning: {json_file} not found, skipping...")
            continue
            
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            # Get base filename without extension for prefix
            base_name = Path(json_file).stem
            if base_name == "results":
                # For results.json, don't add prefix to keep names clean
                file_prefix = ""
            else:
                file_prefix = sanitize_macro_name(base_name).capitalize()
            
            # Generate macros for this file
            file_macros = json_to_latex_macros(data, file_prefix)
            
            if file_macros:
                latex_content.extend([
                    f"% Macros from {json_file}",
                    f"% {len(file_macros)} macros generated",
                    ""
                ])
                
                all_macros.extend(file_macros)
                latex_content.extend(file_macros)
                latex_content.append("")
            
        except json.JSONDecodeError as e:
            print(f"Error parsing {json_file}: {e}")
        except Exception as e:
            print(f"Error processing {json_file}: {e}")
    
    # Add summary at the end
    metadata["total_macros"] = len(all_macros)
    latex_content.extend([
        f"% Summary: {metadata['total_macros']} macros generated from {len(json_files)} files",
        f"% Example usage: \\dataProcessingInitialCorpusSize, \\employmentMetricsUniqueEmployed, etc.",
    ])
    
    # Write the output file
    try:
        with open(output_file, 'w') as f:
            f.write('\n'.join(latex_content))
        
        print(f"Generated {metadata['total_macros']} LaTeX macros in {output_file}")
        return True
        
    except Exception as e:
        print(f"Error writing {output_file}: {e}")
        return False


def main():
    """Main function to process command line arguments and generate LaTeX macros."""
    
    if len(sys.argv) < 2:
        print("Usage: python generate_latex_macros.py <json_files...> [output.tex]")
        print("Example: python generate_latex_macros.py artifacts/results.json artifacts/metadata.json")
        sys.exit(1)
    
    json_files = sys.argv[1:-1] if len(sys.argv) > 2 else sys.argv[1:]
    output_file = sys.argv[-1] if len(sys.argv) > 2 and sys.argv[-1].endswith('.tex') else "artifacts-macros.tex"
    
    # If the last argument doesn't end with .tex, treat it as a JSON file too
    if not output_file.endswith('.tex'):
        json_files = sys.argv[1:]
        output_file = "artifacts-macros.tex"
    
    print(f"Processing JSON files: {json_files}")
    print(f"Output LaTeX file: {output_file}")
    
    success = generate_latex_file(json_files, output_file)
    
    if success:
        print("LaTeX macros generated successfully!")
        
        # Show some example macros for user reference
        print("\nExample macros you can now use in LaTeX:")
        with open(output_file, 'r') as f:
            lines = f.readlines()
            macro_lines = [line.strip() for line in lines if line.strip().startswith('\\newcommand')]
            for macro in macro_lines[:5]:  # Show first 5 macros as examples
                macro_name = macro.split('{')[1].split('}')[0]
                print(f"  {macro_name}")
            if len(macro_lines) > 5:
                print(f"  ... and {len(macro_lines) - 5} more macros")
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()