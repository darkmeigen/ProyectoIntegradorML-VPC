import json
import math
from pathlib import Path
import pandas as pd
import numpy as np

def _clean_value(val):
    """Converts numpy types to python native types, and replaces NaN/Inf with None."""
    if isinstance(val, dict):
        return {k: _clean_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_clean_value(v) for v in val]
    if pd.isna(val) or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return None
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        return float(val)
    return val

def read_metrics_artifact(file_path: str | Path) -> dict:
    """
    Reads a metrics file (JSON, CSV, TXT) and returns a unified structure:
    {
      "success": bool,
      "format": str,
      "source": str,
      "records": list | dict,
      "columns": list,
      "row_count": int,
      "error": str (optional)
    }
    """
    path = Path(file_path)
    
    if not path.exists():
        return {
            "success": False,
            "format": "unknown",
            "source": str(path.as_posix()),
            "records": [],
            "columns": [],
            "row_count": 0,
            "error": "File does not exist"
        }
        
    if path.is_dir():
        return {
            "success": False,
            "format": "unknown",
            "source": str(path.as_posix()),
            "records": [],
            "columns": [],
            "row_count": 0,
            "error": "Path is a directory"
        }
        
    ext = path.suffix.lower()
    
    try:
        # Detect format
        if ext == '.json':
            fmt = "json"
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            data = _clean_value(data)
            
            # JSON could be a list of records or a single dict
            if isinstance(data, list):
                records = data
                cols = list(data[0].keys()) if data else []
            elif isinstance(data, dict):
                records = data
                cols = list(data.keys())
            else:
                records = [data]
                cols = []
                
            return {
                "success": True,
                "format": fmt,
                "source": str(path.as_posix()),
                "records": records,
                "columns": cols,
                "row_count": len(records) if isinstance(records, list) else 1
            }
            
        elif ext == '.csv':
            fmt = "csv"
            df = pd.read_csv(path)
            # Replace nan with None
            df = df.replace([np.inf, -np.inf], np.nan)
            df = df.where(pd.notnull(df), None)
            
            records = df.to_dict(orient='records')
            # Extra cleanup to ensure pure python types (int64 -> int)
            records = [_clean_value(rec) for rec in records]
            
            return {
                "success": True,
                "format": fmt,
                "source": str(path.as_posix()),
                "records": records,
                "columns": list(df.columns),
                "row_count": len(df)
            }
            
        elif ext == '.txt':
            fmt = "txt"
            with open(path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            return {
                "success": True,
                "format": fmt,
                "source": str(path.as_posix()),
                "records": {"content": content},
                "columns": ["content"],
                "row_count": 1
            }
            
        else:
            return {
                "success": False,
                "format": "unsupported",
                "source": str(path.as_posix()),
                "records": [],
                "columns": [],
                "row_count": 0,
                "error": f"Unsupported extension: {ext}"
            }
            
    except json.JSONDecodeError as e:
        return {
            "success": False,
            "format": "json",
            "source": str(path.as_posix()),
            "records": [],
            "columns": [],
            "row_count": 0,
            "error": f"JSON Decode Error: {e}"
        }
    except Exception as e:
        return {
            "success": False,
            "format": ext.strip('.'),
            "source": str(path.as_posix()),
            "records": [],
            "columns": [],
            "row_count": 0,
            "error": str(e)
        }
