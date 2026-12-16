module Runner where

import Control.Monad.Reader
import Control.Monad.State
import Data.Map
import Log
import System.Exit
import System.IO
import Types

defaultState :: St 
defaultState = St { stLogName = "", stCommands = [], stFiles = Data.Map.empty, stLog = [], stMachine = Start}

runMain :: Cnf -> [String] -> St -> IO ()
runMain cnf args st = do
    let (_, st') = runReader (runStateT (functional args) st ) cnf
    st'' <- runIO cnf args st'
    runMain cnf args st''

runCommands :: [Command] -> St -> IO St
runCommands [] st = return (st { stCommands = []})
runCommands (Quit : _) st = do
    exitSuccess
    return st -- So we don't get type errors. It will never reach this.
runCommands ((OpenFile str mode) : r) st = do
    h <- openFile str mode
    hSetBuffering h LineBuffering
    let st' = st { stFiles = (Data.Map.insert str h (stFiles st)) }
    runCommands r st'

runIO :: Cnf -> [String] -> St -> IO St
runIO _ _ st = do
    let commands = stCommands st
        logs = stLog st
        logName = stLogName st
    st' <- runCommands commands st
    saveLogs logName logs st'

saveLogs :: String -> [LogEntry] -> St -> IO St
saveLogs _ [] st = return (st { stLog = []})
saveLogs fname ( h : t) st = do
    let fhandle = Data.Map.lookup fname (stFiles st)
    case fhandle of
        Nothing -> do
            hPutStrLn stderr "Error: log is inaccessible."
            exitFailure 
            return st 
        (Just fl) -> do
            hPutStr fl (show h)
            saveLogs fname t st

exitProgram :: M Int
exitProgram = do
    logEntry (Completed)
    modify (\st -> st { stCommands = (stCommands st ) ++ [Quit]})
    return 0

functional :: [String] -> M Int
functional _ = do
    statePhase <- gets stMachine
    case statePhase of
        Start -> do
            openLogFile
            modify (\st -> st { stMachine = End })
            return 0
        End -> do
            exitProgram
