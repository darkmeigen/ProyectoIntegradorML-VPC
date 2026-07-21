import os
import time
import secrets
import threading

class TempAssetsService:
    def __init__(self, max_items=20, ttl_seconds=180):
        self.cache = {}
        self.max_items = max_items
        self.ttl_seconds = ttl_seconds
        self.lock = threading.Lock()
        
    def add_asset(self, img_array_or_bytes, content_type="image/jpeg"):
        with self.lock:
            # Clean expired
            self._clean_expired()
            
            if len(self.cache) >= self.max_items:
                # remove oldest
                oldest_token = min(self.cache.keys(), key=lambda k: self.cache[k]['created_at'])
                del self.cache[oldest_token]
                
            token = secrets.token_urlsafe(16)
            self.cache[token] = {
                "data": img_array_or_bytes,
                "content_type": content_type,
                "created_at": time.time()
            }
            return token
            
    def get_asset(self, token):
        with self.lock:
            self._clean_expired()
            asset = self.cache.get(token)
            if asset:
                return asset["data"], asset["content_type"]
            return None, None
            
    def remove_asset(self, token):
        with self.lock:
            if token in self.cache:
                del self.cache[token]
                return True
            return False
            
    def _clean_expired(self):
        now = time.time()
        expired = [k for k, v in self.cache.items() if now - v["created_at"] > self.ttl_seconds]
        for k in expired:
            del self.cache[k]
            
    def get_stats(self):
        with self.lock:
            self._clean_expired()
            return {
                "active_items": len(self.cache),
                "maximum_items": self.max_items,
                "ttl_seconds": self.ttl_seconds
            }

temp_assets = TempAssetsService()
