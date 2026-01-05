import configparser

def get_config():
    """
    从 config.ini 文件中读取配置。
    """
    config = configparser.ConfigParser()
    config.read('config.ini')
    return config

def get_config_value(key, default=None):
    """
    从 config.ini 文件中获取指定的配置值。
    会在所有节中搜索指定的键名。
    
    Args:
        key (str): 配置项的键名
        default: 如果配置项不存在时返回的默认值
    
    Returns:
        str: 配置值，如果不存在则返回默认值
    
    Raises:
        ValueError: 当配置文件不存在或格式错误时
    """
    try:
        config = get_config()
        
        # 在所有节中搜索指定的键
        for section_name in config.sections():
            if key in config[section_name]:
                return config[section_name][key]
        
        # 如果没有找到，返回默认值或抛出异常
        if default is not None:
            return default
        raise ValueError(f"config.ini 文件中未找到配置项 '{key}'。")
    
    except Exception as e:
        if default is not None:
            return default
        raise ValueError(f"读取配置文件时发生错误: {e}")