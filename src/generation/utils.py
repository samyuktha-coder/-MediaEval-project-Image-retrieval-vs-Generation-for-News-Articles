# src/generation/utils.py

def build_prompt(title, tags):
    """
    Combines the article title and tags into a single text prompt.
    
    Args:
        title (str): The headline or title of the news article.
        tags (str): Semi-colon-separated keywords/tags associated with the article.
        
    Returns:
        str: A combined prompt string suitable for text-to-image generation.
    """
    tags_str = ', '.join(tags.split(';')) if tags else ''
    prompt = f"{title}."
    if tags_str:
        prompt += f" Keywords: {tags_str}"
    return prompt
