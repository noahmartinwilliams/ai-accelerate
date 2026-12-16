module Log where

import Control.Monad.Reader
import Control.Monad.State
import System.IO
import Types

logEntry :: LogEntry -> M ()
logEntry l = do
    modify (\st -> st { stLog = (stLog st) ++ [l]})
    return ()

openLogFile :: M ()
openLogFile = do
    logName <- reader cnfUseLogFile
    case logName of
        Nothing -> return ()
        (Just fname) -> do
            modify (\st -> st { stLogName = fname, stCommands = (stCommands st) ++ [OpenFile fname WriteMode]})
            logEntry (StartLog)
            return ()
